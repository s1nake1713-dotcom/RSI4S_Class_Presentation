"""Independent V feedback arm. Run as a separate process, never mixed into the first arm."""
from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import os
from pathlib import Path

from . import season
from .season_brain import Researcher
from .season_format import normalize
from .season_objective import validate_goal

BLOCKED = "Per-column fitting exceeds this budget."
REMINDER = ("The same API failed repeatedly. The target is one real matrix. "
            "The sklearn.multioutput module is incompatible: its wrappers create 18080 child fits. "
            "Omit the wrapper and its imports. Fit the underlying regressor directly on Y "
            "using just one fit(X,Y) or use vectorized matrix algebra. "
            "State the underlying method, not an adapter. Never repeat a rejected API.")


def single_thread(raw, task="V"):
    """Only normalize literal parallelism options. Never edit scientific parameters."""
    try:
        tree = ast.parse(normalize(raw, task))
    except (ValueError, SyntaxError, RecursionError, TypeError, OverflowError):
        return raw, []
    changes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in ("n_jobs", "nthread"):
            try:
                value = ast.literal_eval(node.value)
            except (ValueError, TypeError, RecursionError, SyntaxError):
                continue
            if value is None or (type(value) is int and value != 1):
                changes.append(dict(option=node.arg, requested=value, effective=1))
                node.value = ast.Constant(value=1)
    return (ast.unparse(tree) if changes else raw), changes


class RetryResearcher(Researcher):
    active = False

    def propose(self, row, rows, plan, left):
        # Only an execution error counter triggers this feedback, never a score.
        self.active = sum(r.get("error", "").startswith(BLOCKED) for r in rows) >= 2
        row["retry_feedback"] = self.active
        self.record = row
        return super().propose(row, rows, plan, left)

    def ask(self, role, msg, prefix, length, heat):
        if not self.active or role not in ("Task", "Meta"):
            return super().ask(role, msg, prefix, length, heat)
        context = self.context
        try:
            self.context = context.replace("multi-output regression", "matrix regression")
            wording = "native multi-output REGRESSION"
            msg = msg.replace(wording, "matrix regression").replace(BLOCKED,
                       "A per-column adapter would run 18080 separate fits.")
            prefix = prefix.replace(wording, "matrix regression")
            return super().ask(role, msg + "\n" + REMINDER, prefix, length, heat)
        finally:
            self.context = context

    def program(self, row, extra):
        raw = super().program(row, extra)
        text, changes = single_thread(raw)
        if changes:
            self.record.setdefault("thread_changes", []).append(
                dict(attempt=1+int(bool(row["repairs"])), changes=changes))
        return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--max-mae", type=float, default=.05)
    parser.add_argument("--seconds", type=int, default=10800)
    parser.add_argument("--seed", type=int, default=1091)
    args = parser.parse_args()
    if not 10 <= args.seconds <= 86400:
        parser.error("seconds must be 10..86400")
    os.umask(0o077)
    goal = validate_goal("V", args.max_mae, None)
    directory = args.root/"V_agent"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/"lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        policy = args.root/"policy.json"
        info = dict(name="feedback", trigger=2, normalize_threads=True,
                    sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        if policy.exists():
            if season.read(policy) != info:
                raise ValueError("feedback source changed")
        else:
            if (directory/"budget.json").exists():
                raise ValueError("cannot replace an existing primary arm")
            season.save(policy, info)
        # Scoped dependency replacement in this independent CLI only.
        original = season.Researcher
        try:
            season.Researcher = RetryResearcher
            season.session("V", "agent", directory, args.seconds, args.seed, goal)
        finally:
            season.Researcher = original


if __name__ == "__main__":
    main()
