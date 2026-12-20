"""Validate a completed pilot offline and export only the public evidence.

This checks internal consistency of the saved logs, not model performance by
refitting. No model, samples, kit code, or network access is needed.
"""
import argparse
import ast
from hashlib import sha256
import json
import math
from pathlib import Path
import re


STAGES = ("T00", "M00", "T01", "M01", "T02", "F")
TASKS = STAGES[::2]
TOOLS = {"T": ("evaluate", "add", "hypothesis"),
         "M": ("revise_task", "instruction", "basis"),
         "F": ("finish_experiment", "artifact", "reason")}


def check(valid, where):
    if not valid:
        raise ValueError(f"Invalid or inconsistent pilot record: {where}")


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def parse(data):
    obj = json.loads(data, object_pairs_hook=unique)
    json.dumps(obj, allow_nan=False)
    return obj


def fields(obj, names):
    check(isinstance(obj, dict) and set(obj) == set(names.split()), names)


def number(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def protocol():
    # Read the literal prompt definitions without importing the training code.
    tree = ast.parse(Path(__file__).with_name("run.py").read_text(encoding="utf-8"))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in ("GOAL", "OPTIONS"):
                values[key] = ast.literal_eval(node.value)
            elif key in ("TASK", "META", "FINAL"):
                values[key] = values["GOAL"] + ast.literal_eval(node.value.right)
    return values


def inputs(request, stage, role, prompts, expected_enum):
    fields(request, "stage role messages")
    check((request["stage"], request["role"]) == (stage, role), stage)
    system, user = request["messages"]
    fields(system, "role content")
    fields(user, "role content")
    check((system["role"], user["role"]) == ("system", "user"), stage)
    name, first, second = TOOLS[stage[0]]
    before, schema, after = system["content"].split("```")
    spec = ast.literal_eval(schema.strip())
    props = spec["input_schema"]["properties"]
    check(spec["name"] == name and list(props) == [first, second]
          and props[first].get("enum") == expected_enum, stage + " tool")
    check(not any(k in system["content"] for k in
                  ("diagnostic", "oof_mse_x1000", "holdout_mse_x1000", '"history"')),
          stage + " unexpected system context")
    key = {"T": "TASK", "M": "META", "F": "FINAL"}[stage[0]]
    prefix = prompts[key].removesuffix("{inputs}")
    check(user["content"].startswith(prefix), stage + " prompt")
    raw = parse(user["content"][len(prefix):])
    fields(raw, "task")
    return raw["task"]


def verify(root):
    root = Path(root)
    check(not (root / "failure.json").exists(), "failed run")

    def read(name, expected=None):
        data = (root / (name + ".json")).read_bytes()
        if expected is not None:
            check(sha256(data).hexdigest() == expected, name + " digest")
        return parse(data)

    plan, backend, frozen, result = map(read, ("plan", "backend", "frozen", "result"))
    fields(plan, "seed holdout_sha256 train holdout acquired dataset_sha256 kit files sklearn "
                 "feedback task_rounds decision_budget fixed_meta")
    fields(backend, "model revision torch transformers dtype thinking do_sample max_new_tokens")
    fields(frozen, "choice evidence config_sha256 calls")
    fields(result, "choice holdout_mse_x1000 selected seconds calls ensemble_fits")
    check(plan["feedback"] in ("score", "meta") and plan["fixed_meta"] is True, "mode")
    check((plan["train"], plan["holdout"], plan["acquired"]) == (457, 100, 0), "split")
    check(plan["task_rounds"] == 3 and plan["decision_budget"] == result["calls"]
          == len(frozen["calls"]) == 6 and result["ensemble_fits"] == 12, "budget")
    fields(plan["kit"], "agent/task/entry.py agent/meta/entry.py agent/shared/protocol.py example/T00.py")
    fields(plan["files"], "run.py audit.py bridge.py qwen.py model.py demo.py public_data.py")
    hashes = [plan["holdout_sha256"], plan["dataset_sha256"],
              *plan["kit"].values(), *plan["files"].values()]
    check(all(re.fullmatch("[0-9a-f]{64}", x) for x in hashes), "plan digests")
    check(re.fullmatch(r"[\w.-]+(?:/[\w.-]+)?", backend["model"]), "nonpublic model path")
    evidence = read("training")
    check(len(evidence) == 3 and frozen["evidence"] == evidence, "training history")
    fields(frozen["config_sha256"], "T00 T01 T02")
    prompts = protocol()
    policy, seen, actions, diagnostics = [], [], {}, {}

    for stage, call in zip(STAGES, frozen["calls"]):
        fields(call, "stage role request response input_tokens output_tokens seconds")
        kind = stage[0]
        role = "task" if kind == "T" else "meta"
        check((call["stage"], call["role"]) == (stage, role), "call order")
        request = read(stage + ".request", call["request"])
        reply = read(stage + ".reply", call["response"])
        fields(reply, "text complete input_tokens output_tokens seconds")
        check(reply["complete"] is True and all(number(reply[k]) and reply[k] == call[k]
              for k in ("input_tokens", "output_tokens", "seconds")), stage + " completion")
        text = reply["text"].strip()
        if text.startswith("<json>") and text.endswith("</json>"):
            text = text[6:-7]
        raw = parse(text)
        fields(raw, "tool_name tool_input")
        op, first, second = TOOLS[kind]
        fields(raw["tool_input"], f"{first} {second}")
        action = read(stage + ".action")
        check(raw["tool_name"] == op and action == {"op": op, **raw["tool_input"]}
              and all(isinstance(v, str) and v.strip() for v in action.values()), stage + " action")
        actions[stage] = action
        remain = {k: v for k, v in prompts["OPTIONS"].items() if k not in policy}
        choices = {"T": list(remain) if seen else ["baseline"], "M": None, "F": list(TASKS)}[kind]
        data = inputs(request, stage, role, prompts, choices)
        expected = dict(stage=stage, history=seen)
        if kind != "F":
            expected["candidates"] = remain if seen else {}
        if kind == "M" and plan["feedback"] == "meta":
            diagnostic = data["diagnostic"]
            fields(diagnostic, "definition values")
            values = diagnostic["values"]
            check(isinstance(diagnostic["definition"], str) and "Spearman" in diagnostic["definition"]
                  and set(values) == set(remain) and all(number(v) and v <= 1 for v in values.values()),
                  stage + " diagnostic")
            diagnostics[stage] = values
            expected["diagnostic"] = diagnostic
        if kind == "T":
            instruction = "评估初始模型，记录可检验的预期。"
            if seen:
                instruction = actions["M0" + str(len(seen) - 1)]["instruction"]
                check(read(stage + ".instruction") == dict(parent=seen[-1]["id"], instruction=instruction),
                      stage + " revision")
            expected["instruction"] = instruction
        check(data == expected, stage + " information boundary")
        if kind == "T":
            check(action["add"] in choices, stage + " selected feature")
            if seen:
                policy.append(action["add"])
            ordered = [k for k in prompts["OPTIONS"] if k in policy]
            config = read(stage, frozen["config_sha256"][stage])
            check(config == dict(enabled_features=ordered), stage + " features")
            row = evidence[len(seen)]
            fields(row, "id enabled_features hypothesis oof_mse_x1000")
            check(row["id"] == stage and row["enabled_features"] == ordered
                  and row["hypothesis"] == action["hypothesis"] and number(row["oof_mse_x1000"]),
                  stage + " training")
            seen.append(row)

    scores = result["holdout_mse_x1000"]
    fields(scores, "T00 T01 T02")
    choice = actions["F"]["artifact"]
    check(choice in TASKS and choice == frozen["choice"] == result["choice"]
          and result["selected"] == scores[choice] and all(map(number, scores.values()))
          and number(result["seconds"]), "final scores")
    public = dict(plan=plan, backend=backend, frozen=frozen, actions=actions,
                  diagnostics=diagnostics, result=result)
    check(not re.search(r"(?i)(?:https?://|[a-z]:[\\/]|/(?:home|Users|root)/|"
                        r"Bearer\s|(?:sk-|hf_|ghp_)[\w-]{12,}|<json>|\bapi_key\b)",
                        json.dumps(public, ensure_ascii=False)), "sensitive material")
    return public


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = verify(args.run_dir)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, allow_nan=False, ensure_ascii=False, indent=2)
        out.write("\n")
    print("Verified six turns, frozen selection and score records.")
