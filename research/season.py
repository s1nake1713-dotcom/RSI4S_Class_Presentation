"""Run an isolated, time-budgeted competition arm. No test labels are used here."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import signal
import time

import numpy as np

from .decisions import Decisions
from .season_brain import Researcher, REQUEST, prepare, title
from .season_lab import Lab
from .season_objective import review, validate_goal, violation
from .season_claims import audit
from .season_search import configs, fixed
from .sandbox import SandboxError


class Finished(BaseException):
    """A hard wall deadline interrupted the pending attempt."""


def expire(*_):
    raise Finished


def save(path, obj):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def sha(code):
    return hashlib.sha256(code.encode()).hexdigest()


def best_of(rows, limit=None):
    valid = [r for r in rows if r["score"] is not None]
    return max(valid[:limit], key=lambda r: r["score"], default=None)


def eligible(row, budget):
    return row.get("score") is not None and row["submitted"] <= budget


def blank(i):
    return dict(id=i, code="", title="", fraction=None, feedback="", hypothesis="", pilot={},
                repairs=[], score=None, metrics={}, error="", reflection="", calls=0)


def reason(exc):
    return re.sub(r"(?:[A-Za-z]:)?[/\\][^\s'\"<>]+", "<path>",
                  " ".join(str(exc).split()))[:230] or type(exc).__name__


def measured(row):
    return row.get("score") if row.get("score") is not None else row.get("observed_score")


def verify(row, pred, task):
    if task == "V":
        # Both slices of the unlabeled prediction must be informative.
        row["quality"] = [review(pred[:50]), review(pred[50:])]
        if any(p["reason"] for p in row["quality"]):
            problem = next(p["reason"] for p in row["quality"] if p["reason"])
            raise ValueError("Degenerate output: " + problem + ". Predict varying, nontrivial group means.")
    row["verification"] = audit(row["hypothesis"], row["code"], row["events"])
    if row["verification"]["status"] == "mismatch":
        raise ValueError("Implementation mismatch. " + row["verification"]["summary"])


def pipeline(lab, row, text, seen, sources, left, agent, goal, calibrate):
    row["code"] = text
    code = prepare(text, lab.task)
    row.update(title=title(code), code=code)
    row["source"] = sha(code + str(None if calibrate else row["fraction"]))
    if row["source"] in sources:
        raise ValueError("Duplicate program. Change the implementation or effective settings.")
    sources.add(row["source"])
    if left() < 2:
        raise Finished
    start = time.monotonic()
    row["pilot"] = lab.pilot(code, row["fraction"], min(18., left()),
                             calibrate=calibrate, fraction_cap=goal["max_fraction"])
    if calibrate:
        row["fraction"] = row["pilot"]["pilot_fraction"]
    row["pilot_seconds"] = round(time.monotonic()-start, 3)
    if left() < 2:
        raise Finished
    start = time.monotonic()
    events = row["events"] if agent else None
    guard = (lambda output: verify(row, output, lab.task)) if agent else None
    result, pred = lab.submit(code, row["fraction"], seen, min(100., left()), events, guard)
    row["full_seconds"] = round(time.monotonic()-start, 3)
    return result, pred


def finalize(folder, rows, meta, cause):
    best = best_of(rows)
    frozen = dict(task=meta["task"], arm=meta["arm"], cause=cause,
                  wall_seconds=round(time.time()-meta["start"], 3),
                  measured=sum(measured(r) is not None for r in rows),
                  rounds=len(rows), valid=sum(r["score"] is not None for r in rows),
                  calls=sum(r["calls"] for r in rows) + int((folder/"plan.json").exists()), finished=time.time(),
                  winner=best["id"] if best else None,
                  digest=best["digest"] if best else None,
                  public=best["score"] if best else None)
    save(folder/"frozen.json", frozen)
    print("SEALED", frozen, flush=True)


def session(task, arm, folder, seconds, seed, goal, calibrate=False, discover=False):
    if (folder/"frozen.json").exists():
        print("Already sealed", folder)
        return
    meta_file = folder/"budget.json"
    hashes = {s.name: hashlib.sha256(s.read_bytes()).hexdigest()
              for s in sorted(Path(__file__).parent.glob("season*.py")) if s.name in {
                  "season.py", "season_brain.py", "season_api.py", "season_discovery.py", "season_retry.py", "season_format.py", "season_claims.py", "season_objective.py", "season_lab.py", "season_vscore.py", "season_search.py"}}
    for fname in ("sandbox.py", "llm.py", "decisions.py", "design.py"):
        hashes[fname] = hashlib.sha256(Path(__file__).with_name(fname).read_bytes()).hexdigest()
    rules = dict(task=task, arm=arm, seconds=seconds, seed=seed, sources=hashes,
                 pilot_limit=18, full_limit=100, max_repairs=1,
                 goal=goal, calibrate=calibrate, discover=discover,
                 policy="best eligible public score and diagnostic unrestricted best, earliest tie; seal before test")
    if meta_file.exists():
        meta = read(meta_file)
        if any(meta[k] != v for k,v in rules.items()):
            raise RuntimeError("refusing to change a running experiment")
    else:
        meta = dict(**rules, start=time.time())
        save(meta_file, meta)
    deadline = time.monotonic() + seconds - (time.time()-meta["start"])
    def left():
        return deadline-time.monotonic()
    def elapsed():
        return round(seconds-left(), 4)

    rows = [read(f) for f in sorted(folder.glob("round-*.json"))]
    if left() <= 1:
        return finalize(folder, rows, meta, "deadline")
    previous = best_of(rows)
    peak = max((measured(r) for r in rows if measured(r) is not None), default=-1.)
    seen = {r["key"] for r in rows if measured(r) is not None}
    sources = {r["source"] for r in rows if "source" in r}
    sequence = itertools.islice(configs(task), len(rows), None)
    agent = arm == "agent"
    cause = "deadline"
    row = lab = brain = None
    with contextlib.ExitStack() as stack:
        signal.signal(signal.SIGALRM, expire)
        signal.setitimer(signal.ITIMER_REAL, left())
        try:
            lab = Lab(task, folder)
            stack.callback(lab.close)
            if agent:
                llm = stack.enter_context(Decisions(REQUEST[task], "qwen"))
                if discover:
                    from .season_discovery import ToolResearcher
                    brain = ToolResearcher(task, llm, lab.summary(), seed, goal, calibrate)
                else:
                    brain = Researcher(task, llm, lab.summary(), seed, goal, calibrate)
                planfile = folder/"plan.json"
                if not planfile.exists():
                    plan = brain.plan()
                    save(planfile, dict(plan=plan, trace=llm.trace, context=brain.context))
                else:
                    plan = read(planfile)["plan"]
                    brain.i = 1+sum(r["calls"] for r in rows)
                print("PLAN", plan[:240], flush=True)
            while left() > 1.5:
                start = time.monotonic()
                row = blank(len(rows)+1)
                i = row["id"]
                if agent:
                    llm.trace.clear()
                for attempt in range(2 if agent else 1):
                    row.update(code="", title="", error="", pilot={}, events=[], verification={}, quality=[])
                    if attempt and calibrate and "proposed_fraction" in row:
                        row["fraction"] = row["proposed_fraction"]
                    row.pop("source", None)
                    try:
                        if not agent:
                            code, row["fraction"], row["config"] = fixed(task) if arm=="fixed" else next(sequence)
                        elif attempt == 0:
                            code = brain.propose(row, rows, plan, left())
                        elif task == "H" and row["fraction"] is None:
                            code = brain.propose(row, rows, plan, left())
                        else:
                            code = brain.repair({**row, **row["repairs"][-1]})
                        if calibrate:
                            row["proposed_fraction"] = row["fraction"]
                        result, pred = pipeline(lab, row, code, seen, sources, left, agent, goal, calibrate)
                        stamp = elapsed()
                        if stamp > seconds:
                            raise Finished
                        reject = violation(goal, result["metrics"])
                        if (result["score"] > peak or
                                (not reject and (previous is None or result["score"] > previous["score"]))):
                            temp = folder / "leader.tmp.npy"
                            np.save(temp, pred)
                            temp.replace(folder / f"leader-{i:06d}.npy")
                        peak = max(peak, result["score"])
                        row.update(**result, submitted=stamp)
                        if reject:
                            row.update(error=reject, observed_score=row["score"], score=None)
                        seen.add(row["key"])
                        break
                    except (ValueError, TypeError, SyntaxError, OverflowError, IndexError,
                            RecursionError, SandboxError, AttributeError) as exc:
                        row["error"] = reason(exc)
                        if agent and attempt == 0:
                            row["repairs"].append(dict(code=row["code"], error=row["error"],
                                                       hypothesis=row["hypothesis"], fraction=row["fraction"],
                                                       verification=row["verification"], quality=row["quality"],
                                                       events=row["events"]))
                if agent and left() > 5:
                    row["reflection"] = brain.reflect(row, previous)
                row.update(elapsed=elapsed(), seconds=round(time.monotonic()-start, 3))
                if agent:
                    row["calls"] = llm.calls
                    save(folder / f"trace-{i:06d}.json", llm.trace)
                save(folder / f"round-{i:06d}.json", row)
                rows.append(row)
                if row["score"] is not None and (previous is None or row["score"]>previous["score"]):
                    previous = row
                if arm != "search" or i % 10 == 1 or row is previous:
                    print(f"{arm} {task} R{i} {row['elapsed']:.1f}s | {row['title'][:78]} | "
                          f"{row['score']} | {row['error'][:85]}", flush=True)
                row = None
                if arm == "fixed":
                    cause = "single fixed reference"
                    break
        except Finished:
            signal.setitimer(signal.ITIMER_REAL, 0)
            if row is not None and row["id"] > len(rows):
                if not eligible(row, seconds):
                    row.update(score=None, error="Budget exhausted before submission")
                row.update(elapsed=elapsed(), seconds=round(time.monotonic()-start, 3), interrupted=True)
                if brain:
                    row["calls"] = llm.calls
                    save(folder / f"trace-{row['id']:06d}.json", llm.trace)
                save(folder / f"round-{row['id']:06d}.json", row)
                rows.append(row)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        finalize(folder, rows, meta, cause)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("V", "H"))
    parser.add_argument("arm", choices=("agent", "search", "fixed"))
    parser.add_argument("--seconds", type=int, default=10800)
    parser.add_argument("--seed", type=int, default=1091)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--max-mae", type=float, help="V: public MAE limit")
    parser.add_argument("--max-fraction", type=float, help="H: maximum event share")
    parser.add_argument("--pilot-cutoff", action="store_true", help="H agent: calibrate using only training data")
    parser.add_argument("--discover", action="store_true", help="agent-written queries and replanning")
    args = parser.parse_args()
    if args.discover and args.arm != "agent":
        parser.error("--discover is for the agent only")
    goal = validate_goal(args.task, args.max_mae, args.max_fraction)
    if args.pilot_cutoff and (args.task, args.arm) != ("H", "agent"):
        parser.error("--pilot-cutoff is for the H agent")
    if not 10 <= args.seconds <= 86400:
        parser.error("seconds must be 10..86400")
    os.umask(0o077)
    folder = args.root / (args.task+"_"+args.arm)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        session(args.task, args.arm, folder, args.seconds, args.seed, goal, args.pilot_cutoff, args.discover)


if __name__ == "__main__":
    main()
