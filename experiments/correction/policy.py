"""A frozen source cohort and deterministic consistency rules. No training dependencies."""
from hashlib import sha256
import json
from pathlib import Path

from experiments.calibration.policy import site

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/"calibration"/"evidence"/"trial.json"
ARMS = ("A0V0", "A1V0", "A0V1", "A1V1")
LEVELS = ("-30", "-15", "-10", "-5", "-1", "0", "1", "5", "10", "15", "30")
COUNTS = tuple(map(str, range(8)))
GATES = ("通过", "拒绝")


def identifier(x):
    return sha256((json.dumps(x, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode()).hexdigest()


def source_cases():
    """Use only executed forecasts. Agent prompts explicitly select a subset of these fields."""
    if sha256(SOURCE.read_bytes()).hexdigest() != "1cfc9bef966705fb1b69d67d06e4f7696889fa1258d5729c13172b3aa9999673":
        raise ValueError("Expected the published calibration cohort")
    cases = {}
    for d in json.loads(SOURCE.read_text(encoding="utf8"))["seeds"]:
        for arm in ("C0", "C1", "N0", "N1"):
            for i, r in enumerate(d["revisions"][arm]):
                if not r["previous"]:
                    continue
                p = r["prediction"]
                key = json.dumps([d["seed"], p["parent"], p["model"], p["conditions"],
                                  p["numbers"], p["expected"]], sort_keys=True)
                if key in cases:
                    cases[key]["sources"].append(arm)
                    continue
                path = d["arms"][arm]
                first, second = [d["proposals"][pid] for pid in path["proposal_ids"]]
                assert first["anchor"] == "overlap" and path["history"][1] == "overlap"
                fixed = first["explorer"] if i else second["anchor"]
                reserved = p["model"] if i else fixed
                menu = [row["model"] for row in second["full_rows"] if row["model"] != reserved]
                assert len(set(menu)) == 2 and p["model"] not in menu
                focus = next((c for c in p["conditions"] if c.startswith("region_")), "gain")
                cases[key] = dict(id=f"E{len(cases)+1:02d}", seed=d["seed"], split=d["split"],
                                  sources=[arm], stage=p["stage"], parent=p["parent"], model=p["model"],
                                  pred=p, actual=r["actual"], truth=site(p,r["actual"]),
                                  focus=focus, fixed=fixed, menu=menu)
    result = list(cases.values())
    assert len(result) == 15 and sum(c["truth"] != "全对" for c in result) == 9
    assert sum(len(c["sources"]) for c in result) == 26
    return result


def conflicts(focus, f):
    delta, worse, gate = f["delta"], f["worse"], f["gate"]
    errors = []
    if (delta > 0 and worse == 0) or (delta <= 0 and worse == 7):
        errors.append("均值变化与变差次数冲突")
    if gate == "通过" and ((focus == "gain" and (delta >= 0 or worse >= 6))
                          or (focus != "gain" and delta > 10 and worse >= 6)):
        errors.append("已触发拒绝条件却预测通过")
    return errors


def choices(focus, draft, force):
    """Identical repair menu except for removing the inconsistent original under enforcement."""
    choices = {"原报":draft}
    delta, worse = draft["delta"], draft["worse"]

    def offer(name, d, w, g):
        f = dict(delta=float(d), worse=w, gate=g)
        if conflicts(focus, f):
            f["gate"] = "拒绝"
        if conflicts(focus, f):
            raise ValueError("Bad repair")
        if f not in choices.values():
            choices[name] = f

    if conflicts(focus, draft):
        offer("保幅度", delta, max(worse,1) if delta > 0 else min(worse,6), draft["gate"])
        offer("保次数", -1 if worse < 7 else 1, worse, draft["gate"])
        if force:
            del choices["原报"]
    return choices


def observed(focus, check):
    ev = check["evidence"]
    if focus == "gain":
        d, w = -ev["mean"], sum(g < 0 for g in ev["gains"])
    else:
        group = ev["groups"][focus[7:]]
        d, w = 100*group["drift"], group["worse"]
    return dict(delta=d, worse=w, gate="拒绝" if check["failures"] else "通过")


def restated(case, path):
    actual = case["actual"]
    return (path["corrected_gate"] == ("拒绝" if actual else "通过") and
            path["corrected"] == {c:"仍在" if c in actual else "消失" for c in case["pred"]["conditions"]})


def models(case):
    return ["base","overlap",case["fixed"],case["model"],*case["menu"]]
