"""Two feedback steps on the public D0 pool. No independent test data."""
import argparse
from datetime import datetime
import difflib
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import scipy
from scipy.stats import spearmanr
import sklearn
from sklearn.model_selection import StratifiedKFold

import model
from public_data import d0, regions, split, ROOT, DATABASE_HASH
from report import write_report

FIXED = ["loading", "overlap"]
NAMES = dict(loading="元素总量", overlap="同层共掺", interface="邻层界面", radial="径向分布")


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def load_task(path):
    policy = json.loads(path.read_text(encoding="utf-8"))["enabled_features"]
    if len(policy) != len(set(policy)) or not set(policy) <= set(model.OPTIONS):
        raise ValueError("Unrecognized or duplicate feature group")
    return policy


def truth(rows):
    targets = []
    for r in rows:
        lab = r["label"]
        x = np.abs(np.asarray(lab["wavelength_spectrum_x"], dtype=float))
        y = np.asarray(lab["wavelength_spectrum_y"], dtype=float)
        targets.append(np.log10(100. + y[(x > 300.) & (x < 450.)].sum()))
    return np.asarray(targets)


def task(train, features_only, config):
    policy = load_task(config)
    fitted = model.fit("MAT_05", train, policy)
    predictions = model.predict(fitted, features_only)
    pred = np.array([p["target"] for p in predictions])
    if not np.isfinite(pred).all() or len(pred) != len(features_only):
        raise ValueError("Invalid prediction")
    return pred


def diagnose(train, folds, config, cache):
    policy = tuple(load_task(config))
    if policy in cache:
        return cache[policy], True
    pred = np.full(len(train), np.nan)
    for fit, check in folds:
        pred[check] = task([train[i] for i in fit],
                           [dict(inputs=train[i]["inputs"]) for i in check], config)
    residual = truth(train) - pred
    blocks = [model.candidates(r["inputs"]) for r in train]
    signals = {}
    for key in model.OPTIONS:
        if key in policy:
            continue
        values = np.array([b[key] for b in blocks]).T
        signals[key] = max((abs(float(spearmanr(v, residual).statistic)) for v in values
                           if np.ptp(v) > 0 and np.ptp(residual) > 0), default=0.0)
    cache[policy] = (float(1000 * np.mean(residual**2)), signals)
    return cache[policy], False


def trajectory(train, folds, folder, mode, llm, cache):
    folder.mkdir()
    config = folder / "T00.json"
    save(config, dict(enabled_features=[]))
    trace = []
    for t in range(3):
        start = time.perf_counter()
        policy = load_task(config)
        (error, signals), cached = diagnose(train, folds, config, cache)
        row = dict(round=t, policy=policy, oof=error, signals=signals if t < 2 else {},
                   cached_oof=cached, config_sha256=sha256(config.read_bytes()).hexdigest())
        trace.append(row)
        print(f"{mode} T0{t}: {policy} OOF={error:.3f}", flush=True)
        if t == 2:
            row.update(action=None, reason="两次修改已完成，冻结最终配置。")
        else:
            if mode == "fixed":
                action, reason = FIXED[t], "按实验前约定的顺序更新。"
            elif llm:
                from llm_meta import choose
                action, reason, row["usage"] = choose(llm, trace)
            else:
                action = max(signals, key=signals.get)
                reason = f"{NAMES[action]}与折外残差的绝对秩相关最高（{signals[action]:.3f}），下一轮加入该组。"
            if action not in signals:
                raise ValueError("Invalid Meta action")
            row.update(action=action, reason=reason)
            nxt = folder / f"T0{t+1}.json"
            save(nxt, dict(enabled_features=[*policy, action]))
            patch = difflib.unified_diff(config.read_text().splitlines(True), nxt.read_text().splitlines(True),
                                         fromfile=config.name, tofile=nxt.name)
            (folder / f"M0{t}.diff").write_text("".join(patch), encoding="utf-8")
            config = nxt
        row["seconds"] = round(time.perf_counter() - start, 3)
        save(folder / "trace.json", trace)
    return trace, config


def experiment(seed, output, llm):
    start = time.perf_counter()
    train, valid, digest = split(d0(), seed)
    print(f"seed={seed}, train={len(train)}, outer={len(valid)}", flush=True)
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(
        np.zeros(len(train)), [regions(r) for r in train]))
    folder = output / f"seed-{seed}"
    folder.mkdir()
    save(folder / "split.json", dict(seed=seed, train=457, holdout=100, shared_groups=0,
                                     holdout_sha256=digest, acquired=0))
    cache = {}
    fixed, f = trajectory(train, folds, folder / "fixed", "fixed", None, cache)
    trace, a = trajectory(train, folds, folder / "adaptive", "adaptive", llm, cache)
    paths = dict(baseline=f.parent / "T00.json", fixed=f, adaptive=a)
    save(folder / "frozen.json", {k: dict(policy=load_task(p), sha256=sha256(p.read_bytes()).hexdigest())
                                  for k, p in paths.items()})
    # The outer outcomes are used only below, after freezing all three policies.
    predictions = {}
    for key, path in paths.items():
        predictions[key] = task(train, [dict(inputs=r["inputs"]) for r in valid], path)
    y = truth(valid)
    scores = {key: float(np.mean((y - values)**2) * 1000) for key, values in predictions.items()}
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for i, record in enumerate(valid):
            data = dict(sample_id=record["sample_id"], prediction={"target": float(predictions["adaptive"][i])})
            stream.write(json.dumps(data, allow_nan=False) + "\n")
    result = dict(seed=seed, holdout_sha256=digest, **scores, trace=trace, fixed_trace=fixed,
                  calls=sum("usage" in row for row in trace), seconds=round(time.perf_counter()-start, 3))
    save(folder / "result.json", result)
    print(f"seed={seed} {scores}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--llm", help="Enable Meta with this OpenAI-compatible served model name")
    p.add_argument("--out", type=Path, default=ROOT/"runs"/datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= n < 2**32 for n in args.seeds):
        p.error("Use distinct non-negative 32-bit seeds")
    args.out.mkdir(parents=True, exist_ok=False)
    summary = dict(mode="llm" if args.llm else "rule", model=args.llm, fixed_policy=FIXED,
                   planned_seeds=args.seeds, runs=[], database_sha256=DATABASE_HASH,
                   environment=dict(python=platform.python_version(), numpy=np.__version__,
                                    sklearn=sklearn.__version__, scipy=scipy.__version__),
                   code={s.name: sha256(s.read_bytes()).hexdigest() for s in ROOT.glob("*.py")})
    save(args.out / "plan.json", summary)
    for seed in args.seeds:
        summary["runs"].append(experiment(seed, args.out, args.llm))
        save(args.out / "summary.json", summary)
        write_report(summary, args.out / "report.html")
    print("Report:", (args.out / "report.html").resolve())


if __name__ == "__main__":
    main()
