"""Post-freeze descriptive checks. Never import these from the online trial."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .policy import HERE, ARMS, match, site


def contrasts(data):
    """Check whether the first card could precede a change of proposal."""
    out = {}
    for tag in ("C", "N"):
        left, right = tag+"0", tag+"1"
        pairs = []
        for s in data["seeds"]:
            x, y = [[s["calls"][name] for name in s["arms"][k]["calls"]] for k in (left, right)]
            a, b = (s["revisions"][k] for k in (left, right))
            assert a[0]["prediction"] == b[0]["prediction"] and a[0]["model"] == b[0]["model"]
            changed = [i for i in range(7) if x[i]["action"] != y[i]["action"]]
            first = changed[0] if changed else None
            card = b[0]["feedback"] is not None
            same = first is not None and x[first]["attempts"][0]["prompt_sha"] == y[first]["attempts"][0]["prompt_sha"]
            pairs.append(dict(seed=s["seed"], first_card=card, first_action_change=first,
                              same_prompt_at_first_change=same,
                              different_second=a[1]["model"] != b[1]["model"],
                              gain_in_hits=int(b[1]["previous"] and not b[1]["actual"])
                                           -int(a[1]["previous"] and not a[1]["actual"])))
        out[tag] = pairs
    return out


def diagnostics(data):
    """Basic logical implications, not a replacement policy."""
    results = {}
    post = {(r["seed"], r["parent"], r["model"]):r for r in data["opportunities"]}
    for k in ARMS:
        counts = Counter()
        for s in data["seeds"]:
            for p in s["forecasts"][k]:
                t = post[s["seed"], p["parent"], p["model"]]
                actual = t["failures"]
                counts["predicted_pass"] += p["expected"] == "通过"
                counts["pass_hit"] += p["expected"] == "通过" and not actual
                counts["pass_recall_den"] += not actual
                counts["reject_hit"] += int(p["expected"] == "拒绝" and bool(actual))
                counts["assume_old_rejection"] += bool(actual) and all(c in actual for c in p["conditions"])
                counts["joint"] += match(p, actual) == "吻合"
                for code, values in p["numbers"].items():
                    group = "global" if code == "gain" else "subgroup"
                    counts[group+"_n"] += 1
                    counts[group+"_zero_worse"] += values["worse"] == 0
                    counts[group+"_inconsistent"] += ((values["delta"] > 0 and values["worse"] == 0)
                                                       or (values["delta"] <= 0 and values["worse"] == 7))
            for rev in s["revisions"][k]:
                if not rev["previous"]:
                    continue
                expected = match(rev["prediction"], rev["actual"])
                counts["says_not_retested"] += rev["judgment"] == "未复试"
                counts["both_fields_right"] += (rev["judgment"] == expected and
                    rev["error_site"] == site(rev["prediction"], rev["actual"]))
        results[k] = dict(counts)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence"/"trial.json")
    data = json.loads(cli.parse_args().trial.read_text(encoding="utf8"))
    for k, v in diagnostics(data).items():
        print(k, v)
    for tag, rows in contrasts(data).items():
        print(tag, "First divergence with the same prompt before any feedback:",
              [r["seed"] for r in rows if r["same_prompt_at_first_change"]
               and not r["first_card"] and r["first_action_change"] < 6])
        print(tag, "Changed exploration:", [r for r in rows if r["different_second"]])
