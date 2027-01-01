"""Read local compressed evidence only. Do not execute the programs in the records."""
import argparse
import gzip
import json
from pathlib import Path


def summarize(case):
    arm = case["arms"]["agent"]
    rows = arm["rounds"]
    budget, frozen = arm["budget"], arm["frozen"]
    if (len(rows) != frozen["rounds"] or not rows
            or len(rows) != len({r["id"] for r in rows})
            or sum(r["calls"] for r in rows) + 1 != frozen["calls"]):
        raise ValueError("inconsistent round or model call counts")
    measured = [r for r in rows if any(r.get(k) is not None for k in ("score", "raw_score", "observed_score"))]
    if len(measured) != frozen.get("measured", frozen["valid"]):
        raise ValueError("inconsistent measurement count")
    if any(r["submitted"] > budget["seconds"] for r in measured):
        raise ValueError("submission out of budget")
    review = case.get("quality", {})
    failed = {r["id"] for r in review.get("checks", []) + review.get("over_limit", []) if r["reason"]}
    passed = [r for r in measured if r["id"] not in failed and not r.get("excluded")]
    threshold = .05 if budget["task"] == "V" else None
    eligible = [r for r in passed if threshold is None or r["metrics"]["MAE"] <= threshold]
    # Old scoring had no MAE condition. Never swap its locked winner retroactively.
    chosen = case["choice"]["leaders"].get("agent")
    best = max((r for r in passed if r["score"] is not None), key=lambda r:r["score"], default=None)
    if (best and best["id"]) != (chosen and chosen["id"]):
        raise ValueError("locked winner does not match reviewed leaderboard")
    if chosen and (best["score"] != chosen["public"] or best["digest"] != chosen["digest"]):
        raise ValueError("winner score or prediction changed")
    stages = [s for r in rows for s in r.get("repairs", [])+[r]]
    def status(r):
        return r.get("verification", {}).get("status")
    def syntax(r):
        msg = r["error"].lower()
        return any(term in msg for term in ("syntax", "indent", "invalid decimal literal",
            "unterminated string literal", "was never closed", "expected ':'", "empty model assignment", "not a python expression"))
    counts = dict(attempts=len(rows), calls=frozen["calls"], measured=len(measured),
                  usable=len(passed), within_goal=len(eligible),
                  first_pass=sum(not r["repairs"] for r in passed),
                  after_repair=sum(bool(r["repairs"]) for r in passed),
                  syntax_or_placeholder=sum(map(syntax, rows)),
                  timed_out=sum("timed out" in r["error"].lower() for r in rows),
                  scored_per_100=round(100*len(passed)/len(rows), 3),
                  goal_per_100=round(100*len(eligible)/len(rows), 3))
    if "goal" in budget:
        counts.update(blocked_adapter=sum(r["error"].startswith("Per-column fitting") for r in rows),
                      mismatch_attempts=sum(status(s)=="mismatch" for s in stages),
                      rejected_output_attempts=sum(any(q["reason"] for q in s.get("quality", [])) for s in stages),
                      repaired_mismatch=sum(any(status(s)=="mismatch" for s in r["repairs"]) for r in passed),
                      supported=sum(status(r)=="supported" for r in passed),
                      unverified=sum(status(r)=="unverified" for r in passed),
                      feedback_rounds=sum(bool(r.get("retry_feedback")) for r in rows),
                      thread_edits=sum(bool(r.get("thread_changes")) for r in rows))
    scores = {}
    for k, item in case["choice"]["leaders"].items():
        holdout = case["private"][k]
        scores[k] = dict(id=item["id"], public=item["public"], private=holdout["score"],
                         metrics=holdout["metrics"])
    return dict(counts=counts, seconds=budget["seconds"], scores=scores)


def compare(paths):
    output = {}
    common = None
    for label, path in zip(("previous","primary","feedback"), paths, strict=True):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            data = json.load(handle)
        if not data["sealed"] <= data["started"] <= data["finished"]:
            raise ValueError("invalid holdout chronology")
        output[label] = {}
        for t in ("V", "H"):
            case = data[t]
            if label == "feedback" and t == "H":
                if case["choice"] != common["H"]["choice"] or case["private"] != common["H"]["private"]:
                    raise ValueError("feedback report must reuse the same H trial")
                continue
            if label == "feedback":
                if "feedback_policy" not in case["choice"]:
                    raise ValueError("missing separate feedback arm policy")
                for name in ("fixed", "search"):
                    if case["arms"][name] != common["V"]["arms"][name]:
                        raise ValueError("feedback report must reuse the V controls")
            output[label][t] = summarize(case)
            if label == "primary" and output[label][t]["seconds"] != output["previous"][t]["seconds"]:
                raise ValueError("budget mismatch")
        if label == "primary":
            common = data
    if output["feedback"]["V"]["seconds"] != output["primary"]["V"]["seconds"]:
        raise ValueError("feedback budget mismatch")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", nargs=3, type=Path, help="previous, primary, feedback .json.gz")
    result = compare(parser.parse_args().evidence)
    print(json.dumps(result, ensure_ascii=False, indent=2))
