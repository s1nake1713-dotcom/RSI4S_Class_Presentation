"""Verify recorded decisions against the source protocol. Export aggregates only."""
import argparse
from concurrent.futures import Future
import json
import math
from pathlib import Path
import re

from . import run
from .score import snapshot
from .training import digest, key, read, save
from .verify import Verifier


def require(ok, label):
    if not ok:
        raise ValueError("Audit mismatch: " + label)


def fields(obj, names):
    require(isinstance(obj, dict) and set(obj) == set(names.split()), names)


class Replay(Verifier):
    """Use the real verifier with saved checks, without fitting or querying a model."""
    def __init__(self, root, seed, arm, split, checks):
        self.root, self.seed, self.split = root, seed, split
        self.enhanced = arm in ("enhanced", "rule")
        self.reads, self.refits, self.events = set(), {}, []
        self.pool, self.train = self, None
        self.recorded = {}
        for event in checks:
            if "refit" in event:
                r = event["refit"]
                fields(r, "pass n order_max_delta finite min_prediction")
                good = (r["finite"] and r["min_prediction"] >= 2 and
                        r["order_max_delta"] is not None and 0 <= r["order_max_delta"] <= 1e-10)
                require(r["n"] == 457 and r["pass"] is good, "refit bounds")
                self.recorded[event["candidate"]] = r

    def submit(self, fn, train, policy):
        result = Future()
        result.set_result(self.recorded[key(policy)])
        return result


def audit_arm(root, arm, seed, pin, kit):
    folder = root / "arms" / arm / str(seed)
    failed = pin.get("failure", False)
    path = folder / ("failure.json" if failed else "frozen.json")
    require(digest(path) == pin["sha256"], "terminal hash")
    record = read(path)
    fields(record, "seed arm error calls" if failed else
           "seed arm split choice history evidence calls cost seconds")
    require((record["arm"], record["seed"]) == (arm, seed), "arm or seed")
    actions, calls = {}, record["calls"]
    stages = ("T00", "M00", "T01", "M01", "T02", "F")
    pos = 0
    retry = False
    accepted = {}
    for c in calls:
        fields(c, "stage attempt role prompt_sha reply_sha input_tokens output_tokens seconds complete")
        require(arm != "rule" and pos < len(stages), "unexpected call")
        stage = stages[pos]
        role = "task" if stage.startswith("T") else "meta"
        require((c["stage"], c["role"], c["attempt"]) == (stage, role, int(retry)), "stage order")
        prefix = stage + ("-format-retry" if retry else "")
        msg, ans = [folder / (prefix + "." + suffix + ".json") for suffix in ("request","reply")]
        require((digest(msg), digest(ans)) == (c["prompt_sha"], c["reply_sha"]), "message hash")
        reply = read(ans)
        fields(reply, "text input_tokens output_tokens seconds complete")
        require(all(reply[k] == c[k] for k in reply if k != "text"), "reply metadata")
        require(0 < c["input_tokens"] <= 8192 and 0 < c["output_tokens"] <= 512
                and c["seconds"] >= 0, "generation budget")
        invalid = folder / (prefix + ".invalid.json")
        if invalid.exists():
            fields(read(invalid), "error")
            require(not retry or (failed and c is calls[-1]), "exhausted retry")
            retry = True
            continue
        require(c["complete"] is True and c["output_tokens"] < 512, "incomplete generation")
        action = read(folder / (stage + ".action.json"))
        raw = json.loads(reply["text"].strip().removeprefix("<json>").removesuffix("</json>"))
        fields(raw, "tool_name tool_input")
        require(action == dict(op=raw["tool_name"], **raw["tool_input"]), "recorded action")
        actions[stage] = action
        accepted[stage] = (role, retry, read(msg), reply["text"])
        pos += 1
        retry = False
    if failed:
        require(re.fullmatch(r"[A-Za-z_]\w*", record["error"]), "error type")
        return {"failure": record}
    require(pos == (0 if arm == "rule" else 6) and not retry, "successful stages")
    require(len(list(folder.glob("*.request.json"))) == len(calls) ==
            len(list(folder.glob("*.reply.json"))), "message counts")
    require(len(list(folder.glob("*.invalid.json"))) == len(calls)-pos and
            len(list(folder.glob("*.action.json"))) == pos, "attempt counts")

    def ask(stage, prompt, data, api):
        role, again, messages, text = accepted[stage]
        if again:
            first = read(folder / (stage + ".request.json"))
            previous = read(folder / (stage + ".reply.json"))
            invalid = read(folder / (stage + ".invalid.json"))

            def replay_rejected(expected):
                if expected != first:
                    raise RuntimeError("Rejected request contained unexpected context")
                if not previous["complete"]:
                    raise ValueError("Token limit")
                return previous["text"]

            try:
                rejected = run.call(kit, role, stage, prompt, data, api, replay_rejected)
                if any(not isinstance(v, str) or not v.strip() for v in rejected.values()):
                    raise ValueError("Invalid argument")
            except (TypeError, KeyError, ValueError) as exc:
                require(type(exc).__name__ == invalid["error"], "retry error")
            else:
                raise ValueError("Valid first reply was discarded")
            prompt = "上一次调用未通过格式检查。严格使用工具中的枚举值和字段，重发一条完整调用。\n" + prompt

        def recorded(expected):
            require(expected == messages, "feedback boundary " + stage)
            return text

        action = run.call(kit, role, stage, prompt, data, api, recorded)
        require(action == actions[stage], "tool dispatch")
        return action

    checks = read(folder / "checks.json")
    v = Replay(root, seed, arm, record["split"], checks)
    result = run.original(v, ask) if arm == "original" else run.controlled(v, ask, arm == "rule")
    require(result == (record["history"],record["choice"],record["evidence"]), "decision replay")
    require(v.events == checks, "verification checks")
    require(record["cost"] == dict(fold_evaluations=len(v.reads), refits=len(v.refits),
            logical_fits=3*len(v.reads)+len(v.refits), reviews=sum("review" in e for e in checks),
            checks=len(checks), rejected=sum(bool(e["failures"]) for e in checks)), "cost")
    return dict(frozen=record, actions=actions, checks=checks)


def export(root, out, kit):
    require(not out.exists(), "output exists")
    pins = snapshot(root)
    require(pins == read(root / "outer-pins.json"), "pre-score hashes")
    outer = read(root / "outer.json")
    public = {"outer":outer, "plan":read(root / "arms/original/plan.json"),
              "backend":read(root / "arms/original/backend.json")}
    fields(public["plan"], "arm seeds code kit inputs starter")
    fields(public["backend"], "model revision torch transformers dtype thinking do_sample "
                              "max_new_tokens padding max_batch_size seconds_basis")
    for arm in run.ARMS:
        arm_dir = root / "arms" / arm
        require(read(arm_dir/"plan.json") == dict(public["plan"],arm=arm), "common protocol")
        if arm != "rule":
            require(read(arm_dir/"backend.json") == public["backend"], "common backend")
    for pin, row in zip(pins, outer, strict=True):
        fields(row, "seed split scores decisions")
        require(pin["decisions"] == row["decisions"] and pin["seed"] == row["seed"]
                and pin["split"] in (None, row["split"]), "outer decisions")
        require(sorted(row["scores"]) == pin["names"], "outer candidates")
        for r in row["scores"].values():
            fields(r, "mse mae100 groups finite n")
            for k, g in r["groups"].items():
                fields(g, "n mse")
                require(k.isdigit() and g["n"] > 0 and g["mse"] >= 0, "region score")
            require(r["finite"] is True and r["n"] == sum(g["n"] for g in r["groups"].values()) == 100
                    and math.isclose(r["mse"], sum(g["n"]*g["mse"] for g in r["groups"].values())/100,
                                     abs_tol=1e-10), "outer aggregate")
        for arm, decision in pin["decisions"].items():
            public[f"{arm}-{pin['seed']}"] = audit_arm(root, arm, pin["seed"], decision, kit)
    require(snapshot(root) == pins, "states changed")
    txt = json.dumps(public, ensure_ascii=False, allow_nan=False)
    require(not re.search(r"(?i)(?:https?://|[a-z]:[\\/]|/(?:home|data\d*|users|root|opt)/|"
                          r"Bearer\s|(?:sk-|hf_|ghp_)[\w-]{12,}|<json>|\bapi_key\b|"
                          r'"(?:messages|sample_id|label|holdout|predictions|inputs_path)"\s*:)', txt),
            "private content")
    out.mkdir(parents=True)
    for name, data in public.items():
        save(out/(name+".json"), data)
    print("Verified and exported", len(public)-3, "terminal states")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kit", type=Path, default=Path(".local/entries.zip"))
    args = parser.parse_args()
    export(args.root, args.out, args.kit)
