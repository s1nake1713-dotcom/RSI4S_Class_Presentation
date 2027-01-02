"""Cross-check model-authored queries against the original private traces and API metadata."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re

from .season import read, save, measured
from .season_api import describe, inventory, lookup, resolve, signature, trends, used
from .season_seal import inspect_arm, require


def verify(folder):
    budget, frozen, rows = inspect_arm(folder)
    require(budget["discover"], "discovery flag missing")
    task = budget["task"]
    book = inventory(task)
    plan = read(folder/"plan.json")
    first = plan["trace"][0]["input"]
    require(not any(re.search(r"\b"+re.escape(name)+r"\b", first, flags=re.I) for name in book),
            "specific catalog entry in initial planner prompt")
    stats = Counter()
    names = set()
    sample = []
    earlier = []
    for row in rows:
        i = row["id"]
        trace = read(folder/f"trace-{i:06d}.json")
        state = trends(earlier, book)
        earlier.append(row)
        if row.get("interrupted") and measured(row) is None:
            stats["incomplete_rounds"] += 1
            continue
        require(row["discovery"]==state, f"incorrect memory at {i}")
        log = row["lookups"]
        calls = [j for j,e in enumerate(trace) if e["prefix"]=="Query: "]
        require(len(log)==len(calls)>0, f"inconsistent tool log at {i}")
        for item, j in zip(log, calls):
            answer = trace[j]["text"].removeprefix("Query:").strip().splitlines()
            q = (answer or [""])[0][:150]
            require(trace[j]["actor"]=="Meta" and q==item["query"], f"query changed at {i}")
            query_state = state
            if item["retry"]:
                old = used(row["repairs"][0], book) or log[0]["choice"]
                avoid = sorted(set(state["avoid"] + ([old] if old else [])))
                query_state = dict(state, avoid=avoid, explore=True)
                stats["repair_queries"] += 1
            seed = budget["seed"]*10000 + 2*i + int(item["retry"])
            hits = lookup(q,book,query_state,seed) if q else []
            require(hits == item["hits"], f"catalog mismatch at {i}")
            proposed = trace[j+1]
            require(proposed["actor"]=="Meta" and proposed["text"]==item["intent"], f"proposal mismatch {i}")
            require(describe(book,hits) in proposed["input"], f"tool output not sent at {i}")
            name = resolve(item["intent"],book)
            require(name==item["choice"] and item["detail"]==(signature(book,name) if name else ""),
                    f"wrong API details at {i}")
            stats["queries"] += 1
            stats["results_returned"] += int(bool(hits))
            stats["proposal_from_results"] += int(name in hits)
            names.update(hits)
        require(row["hypothesis"] == log[-1]["intent"], f"wrong final hypothesis at {i}")
        check = measured(row) is not None
        fitted = [e["name"] for e in row["events"] if e["method"] in ("fit","partial_fit")]
        selected = log[-1]["choice"]
        matched = bool(selected and selected in fitted and selected in log[-1]["hits"])
        stats["verified_rounds"] += 1
        stats["measured_matching_fit"] += int(check and matched)
        stats["matched_output"] += int(matched)
        stats["explore"] += int(state["explore"])
        stats["repeat_notice"] += int(bool(state["repeated"]))
        if state["explore"] and state["last"] and selected:
            stats["comparable_choices"] += 1
            stats["changed_choice"] += int(state["last"] != selected)
            if state["last"] != selected and matched and check:
                stats["new_choice_measured"] += 1
                if len(sample)<8:
                    sample.append(dict(id=i, previous=state["last"], choice=selected, score=measured(row)))
    return dict(task=task, catalog_size=len(book), distinct_returned=len(names), counts=dict(stats),
                examples=sample, calls=frozen["calls"], rounds=frozen["rounds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    root = parser.parse_args().root
    report = {t:verify(root/f"{t}_agent") for t in ("V","H")}
    save(root/"queries.json",report)
    for task, r in report.items():
        print(task, r["counts"])
