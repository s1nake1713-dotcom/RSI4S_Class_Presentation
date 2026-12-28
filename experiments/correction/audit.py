"""Offline reconstruction of the paired correction experiment from released records."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from math import isclose, isfinite

from experiments.ablation.audit import gate, require
from experiments.calibration.audit import audit as prior_audit, request_count
from experiments.hybrid.audit import check_sources

from .policy import ARMS, HERE, source_cases

PRIOR = HERE.parent / "calibration/evidence/trial.json"


def diagnosis(prediction, failures):
    changed = any((state == "仍在") != (code in failures)
                  for code, state in prediction["conditions"].items())
    gate_error = (prediction["expected"] == "拒绝") != bool(failures)
    return {(False, False):"全对", (True, False):"仅条件错", (False, True):"仅验收错",
            (True, True):"两者错"}[changed, gate_error]


def original_cases(source):
    """Identify all executed retests. Ignore wording and self-review for deduplication."""
    result = {}
    for d in source["seeds"]:
        for arm in ("C0", "C1", "N0", "N1"):
            for i, rev in enumerate(d["revisions"][arm]):
                if not rev["previous"]:
                    continue
                pred = rev["prediction"]
                node = d["nodes"][d["arms"][arm]["steps"][i]]
                check = node["checks"][rev["model"]]
                require(rev["actual"] == check["failures"], "Archived measurement changed")
                key = (d["seed"], pred["parent"], pred["model"],
                       json.dumps(pred["conditions"], sort_keys=True),
                       json.dumps(pred["numbers"], sort_keys=True), pred["expected"])
                row = result.setdefault(key, dict(seed=d["seed"], pred=pred, check=check,
                                                  site=diagnosis(pred, rev["actual"]), sources=[]))
                require(row["check"] == check, "Conflicting observations for archived case")
                row["sources"].append(arm)
    rows = list(result.values())
    require(len(rows) == 15 and sum(len(r["sources"]) for r in rows) == 26
            and sum(r["site"] == "全对" for r in rows) == 6, "Incorrect fixed sample")
    return rows


def check_scores(scores, models):
    require(set(scores) == models | {"loading+overlap"}, "Incorrect set of held-out models")
    for score in scores.values():
        groups = score["groups"].values()
        require(score["finite"] and score["n"] == sum(g["n"] for g in groups) == 100
                and isclose(score["mse"], sum(g["n"]*g["mse"] for g in groups)/100),
                "Invalid held-out score")


def pin(record):
    raw = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    return sha256(raw.encode("utf8")).hexdigest()


def verify_reference(case, row, old, common):
    p = row["pred"]
    first = p["stage"] == "T01"
    path = old["arms"][row["sources"][0]]
    a, b = [old["proposals"][label] for label in path["proposal_ids"]]
    fixed = b["anchor"] if first else a["explorer"]
    focus = next((c for c in p["conditions"] if c.startswith("region_")), "gain")
    require((case["pred"], case["sources"], case["truth"], case["focus"]) ==
            (p, row["sources"], row["site"], focus), "Changed prediction or reference verdict")
    require((case["stage"], case["parent"], case["model"], case["fixed"], case["split"]) ==
            (p["stage"], p["parent"], p["model"], fixed, old["split"]), "Different starting state")
    require(case["actual"] == row["check"]["failures"] and case["checks"][p["model"]] == row["check"],
            "Different archived measurement")
    blocked = b["anchor"] if first else b["explorer"]
    require(len(case["menu"]) == 2 and set(case["menu"]) == set(b["available"]) - {blocked},
            "Unmatched next experiment")
    checks, summary, scores = case["checks"], case["summary"], case["scores"]
    required = {"base", "overlap", p["model"], fixed, *case["menu"]}
    require(len(required) == 6 and set(checks) == required - {"base"}
            and set(summary) == required, "Wrong coverage of fixed and hidden candidates")
    check_scores(scores, required)
    for name in required:
        train = summary[name]
        if name in old["summary"]:
            require(train == old["summary"][name], "Old training measurements changed")
        if name in old["scores"]:
            require(isclose(scores[name]["mse"], old["scores"][name]["mse"], abs_tol=1e-9),
                    "Held-out score changed for the same configuration")
        key = (case["seed"], name)
        prior = common.setdefault(key, (train, checks.get(name), scores[name]["mse"]))
        require(prior == (train, checks.get(name), scores[name]["mse"]), "Inconsistent panel")
        if name == "base":
            continue
        check, parent = checks[name], "overlap" if "+" in name else "base"
        gate(check, train["fit"])
        require(isclose(check["evidence"]["mean"], summary[parent]["mse"]-train["mse"], abs_tol=1e-9),
                "Candidate compared with wrong parent")
        for group in check["evidence"]["groups"].values():
            require(0 <= group["worse"] <= 7 and group["flag"] ==
                    (group["drift"] > .1 and group["worse"] >= 6), "Incorrect regional diagnostics")
    require(not checks["overlap"]["failures"], "Invalid common parent")


STAGES = ("T00", "M00", "M01", "T01", "M01", "T02", "F")
OPS = ("initial_plan", "check_history", "revise_claim", "forecast_pair", "register_pair",
       "choose_experiment", "select_model")


def inconsistent(focus, f):
    d, n = f["delta"], f["worse"]
    impossible = (n == 0 and d > 0) or (n == 7 and d <= 0)
    blocked = (d >= 0 or n >= 6) if focus == "gain" else (n >= 6 and d > 10)
    return impossible or (blocked and f["gate"] == "通过")


def repair_options(focus, draft, forced):
    if not inconsistent(focus, draft):
        return {"原报":draft}
    result = {} if forced else {"原报":draft}
    d, n = draft["delta"], draft["worse"]
    count = max(n, 1) if d > 0 else min(n, 6)
    for name, amount, worse in (("保幅度", d, count), ("保次数", 1 if n == 7 else -1, n)):
        option = dict(delta=float(amount), worse=worse, gate=draft["gate"])
        if inconsistent(focus, option):
            option["gate"] = "拒绝"
        require(not inconsistent(focus, option), "Invalid registered repair")
        if option not in result.values():
            result[name] = option
    return result


def check_pairs(c, totals):
    for a, b, stop in (("A0V0", "A0V1", 2), ("A1V0", "A1V1", 2),
                       ("A0V0", "A1V0", 4), ("A0V1", "A1V1", 4)):
        left, right = (c["arms"][k]["calls"] for k in (a, b))
        identical = True
        for x, y in zip(left[:stop], right[:stop], strict=True):
            same = x["attempts"][0]["prompt_sha"] == y["attempts"][0]["prompt_sha"]
            require(not identical or same, "Intervention before the assigned stage")
            totals["pretreatment_pairs"] += 1
            totals["same_prompts"] += same
            identical = identical and (x["action"] == y["action"])
            totals["same_actions"] += x["action"] == y["action"]
        if identical:
            totals["matched_prefixes"] += 1
            intervened = c["arms"][a]["ruling"] != c["arms"][b]["ruling"] if stop == 2 else any(inconsistent(c["focus"], f)
                                           for f in c["arms"][a]["draft"].values())
            equal = left[stop]["attempts"][0]["prompt_sha"] == right[stop]["attempts"][0]["prompt_sha"]
            require(intervened != equal, "Wrong treatment at the branch point")


def verify_path(c, arm, path, totals):
    calls = path["calls"]
    actions = [call["action"] for call in calls]
    require(tuple(call["stage"] for call in calls) == STAGES
            and tuple(a["op"] for a in actions) == OPS, "Wrong call sequence or budget")
    require(path["logical_fits"] == 110, "Changed fit budget")
    totals["paths"] += 1
    totals["online_calls"] += len(calls)
    totals["logical_fits"] += path["logical_fits"]
    for call, stage in zip(calls, STAGES, strict=True):
        totals["online_requests"] += request_count(call, stage)
        totals["tokens"] += sum(t["input_tokens"]+t["output_tokens"] for t in call["attempts"])
    prior, review, revise, propose, register, pick, select = actions
    force, verify = arm.startswith("A1"), arm.endswith("V1")
    focus = c["focus"]
    initial, chosen = path["initial"], path["chosen"]
    require(initial in c["menu"] and chosen in c["menu"], "Exploration outside menu")
    require(initial == prior["initial"] and chosen == pick["chosen"] and
            path["raw_site"] == review["site"], "Changed choice or self-review")
    require(path["corrected"] == {code:revise[code] for code in c["pred"]["conditions"]}
            and path["corrected_gate"] == revise["gate"] in ("拒绝", "通过")
            and set(path["corrected"].values()) <= {"仍在", "消失"}
            and path["revision"] == revise["revision"] and path["revision"].strip()
            and select["update"].strip(), "Altered correction")
    classes = ("全对", "仅条件错", "仅验收错", "两者错")
    require(path["raw_site"] in classes and path["ruling"] ==
            (c["truth"] if verify else path["raw_site"]), "Wrong adjudication")
    totals["verifier_overrides"] += verify and path["raw_site"] != c["truth"]
    expected = {code:"仍在" if code in c["actual"] else "消失" for code in c["pred"]["conditions"]}
    true_gate = "拒绝" if c["actual"] else "通过"
    accurate = path["corrected"] == expected and path["corrected_gate"] == true_gate
    totals["restated_errors" if c["truth"] != "全对" else "restated_controls"] += accurate
    for key in ("prior", "draft", "options", "final"):
        require(set(path[key]) == set(c["menu"]), "Incomplete future forecasts")
    for i, model in enumerate(c["menu"], 1):
        for stage, declaration in (("prior", prior), ("draft", propose)):
            d, n, g = (declaration[key+str(i)] for key in ("d", "w", "g"))
            require(isfinite(float(d)) and n in tuple("01234567")
                    and g in ("通过", "拒绝") and path[stage][model] ==
                    dict(delta=float(d), worse=int(n), gate=g), "Invalid declaration")
        draft = path["draft"][model]
        options = repair_options(focus, draft, force)
        require(path["options"][model] == options, "Incorrect consistency intervention")
        final = path["final"][model]
        key = register[("one", "two")[i-1]]
        require(key in options and final == options[key], "Changed registration")
        require(not force or not inconsistent(focus, final), "Invalid forced registration")
        totals["inconsistent_drafts"] += inconsistent(focus, draft)
        totals["inconsistent_finals"] += inconsistent(focus, final)
    other = c["fixed"] if c["stage"] == "T01" else c["model"]
    legal = [k for k in (other, chosen) if not c["checks"][k]["failures"]] or ["overlap"]
    require(legal == path["eligible"] and
            select["artifact"] == path["artifact"] in legal, "Illegal model selection")
    totals["changed_choices"] += initial != chosen
    totals["chosen_passes"] += not c["checks"][chosen]["failures"]


def audit(data):
    plan = data["plan"]
    check_sources(plan)
    required = {"correction/"+name for name in ("design.py", "policy.py", "protocol.md", "trial.py")}
    required.add("calibration/evidence/trial.json")
    require(required.issubset(plan["code"]), "Incomplete implementation and source pins")
    source = json.loads(PRIOR.read_text(encoding="utf8"))
    prior_audit(source)
    require(data["backend"] == source["backend"] and all(
        plan[k] == source["plan"][k] for k in ("inputs", "kit", "source_sha256")),
        "Changed training cache, history or language model")
    by_seed = {d["seed"]:d for d in source["seeds"]}
    expected, cases = source_cases(), data["cases"]
    evidence = original_cases(source)
    ids = [c["id"] for c in expected]
    require(len(set(ids)) == 15 and [c["id"] for c in cases] == ids
            and set(data["pins"]) == set(data["frozen"]) == set(ids), "Incomplete fixed sample")
    totals, common = Counter(), {}
    for c, spec, row in zip(cases, expected, evidence, strict=True):
        cid = c["id"]
        require(data["pins"][cid] == pin(c), "Case changed after export")
        require({k:c[k] for k in spec} == spec and c["seed"] == row["seed"],
                "Case differs from frozen protocol")
        verify_reference(c, row, by_seed[c["seed"]], common)
        require(set(c["arms"]) == set(data["frozen"][cid]) == set(ARMS), "Incomplete factorial")
        totals["cases"] += 1
        totals["errors" if c["truth"] != "全对" else "controls"] += 1
        for arm in ARMS:
            path = c["arms"][arm]
            require(pin(path) == data["frozen"][cid][arm], "Path changed after scoring")
            verify_path(c, arm, path, totals)
        check_pairs(c, totals)
    totals["outer_fits"] = len(common)
    return dict(totals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    args = cli.parse_args()
    print(audit(json.loads(args.trial.read_text(encoding="utf8"))))
