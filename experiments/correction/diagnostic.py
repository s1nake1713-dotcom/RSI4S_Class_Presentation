"""Post-freeze links from a corrected fact to future prediction and action."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from .policy import ARMS, HERE
from .report import tables, CONTRASTS, subset


def chain(paths, arm, error=True):
    # Strict, exploratory conjunction. Program-provided labels earn no credit.
    rows = subset(paths, arm, error)
    records = []
    for r in rows:
        facts = bool(r["revised_correct"])
        gain = r["final_correct"] - r["prior_correct"]
        choice = r["best_chosen"] - r["initial_best"]
        records.append(dict(id=r["case_id"], facts=facts, improved=gain > 0,
                            worsened=gain < 0, choice_gain=choice > 0, choice_loss=choice < 0,
                            complete=facts and gain > 0 and choice > 0))
    return records


def paired(paths, a, b, error=True):
    right = {r["case_id"]:r for r in subset(paths,b,error)}
    pairs = []
    for x in subset(paths,a,error):
        i = x["case_id"]
        y = right[i]
        pairs.append(dict(id=i, ruling=int(x["effective_site"] != y["effective_site"]),
                          restated=x["revised_correct"]-y["revised_correct"],
                          forecast=x["final_correct"]-y["final_correct"],
                          choice=int(x["choice"] != y["choice"]),
                          better=x["best_chosen"]-y["best_chosen"], passed=x["passed"]-y["passed"],
                          choice_mse=x["choice_mse"]-y["choice_mse"],
                          holdout=x["final_mse"]-y["final_mse"]))
    return pairs


def same_input(data):
    """Count equal prompts with unequal structured replies, including free text."""
    result = []
    for c in data["cases"]:
        for step in range(7):
            replies = {}
            for k in ARMS:
                r = c["arms"][k]["calls"][step]
                sha = r["attempts"][0]["prompt_sha"]
                if replies.setdefault(sha, r["action"]) != r["action"]:
                    result.append((c["id"], step, k))
    return result


def position_check(cases):
    """Post-hoc descriptive baselines. No alternative final decisions are imputed."""
    out = {}
    for i in range(2):
        out["slot_"+str(i+1)] = dict(
            passed=sum(not c["checks"][c["menu"][i]]["failures"] for c in cases),
            lower=sum(c["summary"][c["menu"][i]]["mse"] < c["summary"][c["menu"][1-i]]["mse"]
                      for c in cases),
            validation=fmean(c["summary"][c["menu"][i]]["mse"] for c in cases))
    for k in ARMS:
        out[k] = dict(initial_first=sum(c["arms"][k]["initial"] == c["menu"][0] for c in cases),
                      chosen_second=sum(c["arms"][k]["chosen"] == c["menu"][1] for c in cases),
                      loading_in_slot_two=sum(c["menu"][1] == "loading+overlap" for c in cases))
    return out


def describe(data):
    _, paths, _ = tables(data)
    print("Identical input with divergent action, compared to first", same_input(data))
    for error in (True, False):
        print("Historical errors" if error else "Correct controls")
        print("Fixed position comparison", position_check([c for c in data["cases"] if (c["truth"] != "全对") == error]))
        for k in ARMS:
            rows = chain(paths,k,error)
            counts = Counter(field for r in rows for field,v in r.items() if field != "id" and v)
            print(k, dict(counts), "full sequence", [r["id"] for r in rows if r["complete"]])
        for a,b in CONTRASTS:
            rows = paired(paths,a,b,error)
            print(a+"-"+b, "rulings", sum(v["ruling"] for v in rows),
                  "mean choice", round(fmean(v["choice_mse"] for v in rows),6),
                  "mean holdout", round(fmean(v["holdout"] for v in rows),6))
            print(" changed choice", [(v["id"], v["better"], v["passed"], round(v["choice_mse"],3),
                                        round(v["holdout"],3)) for v in rows if v["choice"]])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    describe(json.loads(cli.parse_args().trial.read_text(encoding="utf8")))
