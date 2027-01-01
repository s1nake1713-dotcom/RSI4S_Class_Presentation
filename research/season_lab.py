"""Masked numerical competitions. Generated programs see arrays through stdin only."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import sandbox


def digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def run_numeric(code, arrays, timeout):
    """Use a fresh process and the same memory, network and CPU limits for both arms."""
    xs = [np.ascontiguousarray(a, dtype="<f4") for a in arrays]
    shape = (len(xs[-1]),) + xs[1].shape[1:]
    if sum(x.nbytes for x in xs) > 165 * 1024**2 or not 0 < timeout <= 120:
        raise ValueError("invalid workload")
    header = json.dumps(["contest", code, [x.shape for x in xs]]).encode()
    data = header + b"\n" + b"".join(x.tobytes() for x in xs)
    try:
        raw = sandbox._invoke(data, timeout, int(np.prod(shape)) * 4 + 4096, contest=True)
    except subprocess.TimeoutExpired:
        raise ValueError(f"Timed out after {timeout:.1f}s. Reduce complexity.") from None
    if not raw.startswith(b"NUM1"):
        raise ValueError(str(json.loads(raw.decode()).get("error", "invalid program"))[:250])
    values = np.frombuffer(raw[4:], dtype="<f4")
    if values.size != np.prod(shape) or not np.isfinite(values).all():
        raise ValueError(f"expected finite predictions {shape}")
    return values.reshape(shape)


def ranked(pred, frac):
    if not 0.01 <= frac <= .5:
        raise ValueError("fraction outside allowed interval")
    order = np.argsort(-pred, kind="stable")
    ranks = np.empty(len(pred), int)
    ranks[order] = np.arange(len(order), 0, -1)
    return ranks, ranks > len(pred) - round(len(pred) * frac)


def ams(selected, y, weight):
    s = float(weight[selected & y].sum())
    b = float(weight[selected & ~y].sum())
    return float(np.sqrt(max(0., 2 * ((s+b+10) * np.log1p(s/(b+10)) - s))))


def evaluate_h(pred, frac, truth):
    _, selected = ranked(pred, frac)
    return dict(score=ams(selected[truth["ix"]], truth["y"], truth["w"]),
                metrics=dict(fraction=frac))


class VScore:
    """Trusted scoring process has no channel to the language model."""
    def __init__(self, phase):
        self.process = subprocess.Popen(
            [os.environ["MAT_PLANNER_PYTHON"], "-u", "-m", "research.season_vscore", phase],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.base = self.read()

    def read(self):
        for line in self.process.stdout:
            if line.startswith("METRICS "):
                return json.loads(line[8:])
        raise RuntimeError("score worker exited")

    def score(self, path):
        self.process.stdin.write(str(path.resolve()) + "\n")
        self.process.stdin.flush()
        return self.read()

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=40)


class Lab:
    def __init__(self, task, folder):
        self.task = task
        self.path = folder / "current.npy"
        if task == "V":
            with np.load("design.npz") as a:
                z = a["X"][:, [0, 1, 3, 4] + list(range(5, 305))].copy()
                z[:, :2] = np.log1p(z[:, :2])
                z = (z - z[:150].mean(0)) / (1e-5 + z[:150].std(0))
                self.arrays = [z[:150], a["Y"], z[150:]]
            self.judge = VScore("validation")
        elif task == "H":
            with np.load("events.npz") as a:
                self.arrays = [a[key] for key in ["X", "y", "w", "Q"]]
            self.truth = dict(np.load("judge_H_b.npz"))
        else:
            raise ValueError(task)
        self.order = np.random.default_rng(7141).permutation(len(self.arrays[0]))

    def summary(self):
        x, y = self.arrays[:2]
        if self.task == "H":
            w = self.arrays[2]
            return (f"Train signal share {y.mean():.4f}, missing entries {(x==-999).mean():.3f}, "
                    f"median signal weight {np.median(w[y==1]):.5g}, background {np.median(w[y==0]):.5g}.")
        return (f"Training response mean {y.mean():.5g}, median {np.median(y):.5g}, "
                f"average within-column std {y.std(0).mean():.5g}, "
                f"mean absolute deviation from column means {abs(y-y.mean(0)).mean():.5g}.")

    def pilot(self, code, fraction, timeout):
        """Separate train-only evidence, never used as an extra leaderboard submission."""
        n, m = (120, 30) if self.task == "V" else (30000, 12000)
        fit, val = self.order[:n], self.order[n:n+m]
        data = [v[fit] for v in self.arrays[:-1]] + [self.arrays[0][val]]
        z = run_numeric(code, data, timeout)
        target = self.arrays[1][val]
        if self.task == "V":
            return dict(inner_MAE=float(abs(z.clip(0, 12)-target).mean()),
                        inner_spread=float(z.std(0).mean()), clip_rate=float(((z<0)|(z>12)).mean()))
        if np.unique(z).size < 20:
            raise ValueError("Need continuous event scores, not binary labels")
        _, selected = ranked(z, fraction)
        w = self.arrays[2][val].astype(float) * (len(self.order) / m)
        return dict(inner_AMS=ams(selected, target.astype(bool), w),
                    inner_precision=float(target[selected].mean()))

    def submit(self, code, fraction, seen, timeout):
        raw = run_numeric(code, self.arrays, timeout)
        extra = {}
        if self.task == "V":
            # Declared before the run. Exactly the same conversion for every arm and split.
            pred = raw.clip(0, 12)
            extra["clip_rate"] = float((pred[:50] != raw[:50]).mean())
            public = pred[:50]
            key = digest(public)
        else:
            if np.unique(raw).size < 20:
                raise ValueError("Need continuous event scores")
            pred = public = raw
            key = digest(ranked(pred, fraction)[1])
        if key in seen:
            raise ValueError("Same submitted decisions as an earlier run. Change direction.")
        if self.task == "V":
            np.save(self.path, public)
            result = self.judge.score(self.path)
        else:
            result = evaluate_h(pred, fraction, self.truth)
        result["metrics"].update(extra)
        result.update(key=key, digest=digest(pred))
        return result, pred

    def close(self):
        if self.task == "V":
            self.judge.close()
