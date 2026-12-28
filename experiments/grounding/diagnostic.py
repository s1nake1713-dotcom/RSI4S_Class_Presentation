"""Post-run paired checks. Presentation order is not an independent replicate."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from .policy import HERE, SOURCE
from .report import tables


def comparisons(rows):
    """Within each displayed order, compare the two fresh branches."""
    index = {(r["case_id"], r["arm"]):r for r in rows}
    result = []
    for cid in sorted({r["case_id"] for r in rows}):
        for order in ("F", "R"):
            a, b = (index[cid,order+suffix] for suffix in ("0", "1"))
            deltas = {k:b[k]-a[k] for k in ("revised_correct","final_correct","passed",
                                             "lower_mse","best_chosen","choice_mse","final_mse")}
            result.append(dict(id=cid+order, before=a["choice"], after=b["choice"],
                               cited=b["citations_ok"], restated=b["revised_correct"],
                               passable=b["passable"], **deltas))
    return result


def slot_counts(rows, condition, stage="choice"):
    """Separate always-first, always-second and stable feature identity."""
    paths = {(r["case_id"], r["order"]):r for r in rows if r["evidence"] == condition}
    counts = Counter()
    for cid in sorted({r["case_id"] for r in rows}):
        f, r = (paths[cid,k] for k in "FR")
        key = "initial_position" if stage == "initial_choice" else "position"
        if f[stage] == r[stage]:
            assert f[key] != r[key]
            counts["same "+f[stage]] += 1
        else:
            assert f[key] == r[key]
            counts["slot "+str(f[key])] += 1
    return dict(counts)


def registration_counts(data, errors, e):
    rows = [c["arms"][o+str(e)] for c in data["cases"] if (c["truth"] != "全对")==bool(errors)
            for o in ("F","R")]
    return {stage:dict(Counter(tuple(p[stage][m]["gate"] for m in p["menu"]) for p in rows))
            for stage in ("prior","draft","final")}


def control_changes(data):
    """Historical A1V1 is a reproducibility check, never the treatment comparator."""
    old = json.loads(SOURCE.read_text(encoding="utf8"))["cases"]
    changes = []
    for c, prev in zip(data["cases"],old,strict=True):
        assert c["id"] == prev["id"]
        a, b = prev["arms"]["A1V1"], c["arms"]["F0"]
        for x, y in zip(a["calls"], b["calls"], strict=True):
            if x["action"] != y["action"]:
                changes.append((c["id"], x["action"]["op"],
                                x["attempts"][0]["prompt_sha"] == y["attempts"][0]["prompt_sha"],
                                a["chosen"] != b["chosen"],
                                a["artifact"] != b["artifact"]))
                break
    return changes


def diagnose(data):
    print("Control rerun, first divergent action, same prompt, choice and artifact changed:", control_changes(data))
    _, paths, _ = tables(data)
    for errors in (1,0):
        rows = [r for r in paths if r["was_error"] == errors]
        pairs = comparisons(rows)
        print("Errors" if errors else "Controls", "changed choices")
        for p in pairs:
            if p["before"] != p["after"]:
                print(p)
        for k in ("revised_correct","final_correct","passed","lower_mse","best_chosen"):
            print(k, "improved", [p["id"] for p in pairs if p[k] > 0],
                  "worsened", [p["id"] for p in pairs if p[k] < 0])
        for e in (0,1):
            group = [r for r in rows if r["evidence"] == e]
            print(e, "initial", slot_counts(rows,e,"initial_choice"), "chosen", slot_counts(rows,e))
            print("predict pass by slot", registration_counts(data, errors, e))
            for n in (1,2):
                g = [r for r in group if r["passable"] == n]
                if g:
                    print("passable", n, len(g), "pass/lower/best, validation",
                          *(sum(r[k] for r in g) for k in ("passed","lower_mse","best_chosen")),
                          fmean(r["choice_mse"] for r in g))
            print("changed since initial", [(r["case_id"]+r["order"], r["best_chosen"]-r["initial_best"])
                                            for r in group if r["changed"]])
        print("numerical citation x restatement", dict(Counter((p["cited"],p["restated"]) for p in pairs)))
        print("citation errors", [(r["case_id"]+r["order"], r["citation_errors"])
                                  for r in rows if r["citation_errors"]])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    diagnose(json.loads(cli.parse_args().trial.read_text(encoding="utf8")))
