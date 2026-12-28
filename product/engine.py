"""Execute a MAT_05 job. python -m product.engine --output .local/delivery"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import csv
import io
import inspect
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold

from . import bands as model
from public_data import d0, regions, split, ROOT
from .portable import export_model

HERE = Path(__file__).resolve().parent
NAMES = dict(loading="元素总量", overlap="同层共掺", interface="邻层界面", radial="径向分布")
ANCHOR = ("loading", "overlap")
KEYS = ("gbr_d5", "hgb", "gbr_d3")
DEFAULT = np.array([.45, .35, .20])
# Search on out-of-fold predictions without re-training the base learners.
GRID = np.array([DEFAULT] + [[a/10, b/10, (10-a-b)/10] for a in range(11) for b in range(11-a)])


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def name(policy):
    return " + ".join(NAMES[k] for k in policy) or "T00 起始模型"


def targets(rows, band):
    return np.array([model._label_target(r["label"], band) for r in rows])


def train_fold(rows, indices, policy, band):
    train, check = indices
    predictor = model.fit("MAT_05", [rows[i] for i in train], policy, band)
    X = model.features([{"inputs": rows[i]["inputs"]} for i in check], policy)
    return check, np.column_stack([predictor["models"][k].predict(X) for k in KEYS])


def scores(y, pred):
    return dict(mse=float(1000 * np.mean((y-pred)**2)), mae=float(np.mean(abs(y-pred))))


def options(train, residual, remaining):
    features = [model.candidates(row["inputs"]) for row in train]
    candidates = []
    for key in remaining:
        columns = np.asarray([f[key] for f in features]).T
        strength = max((abs(spearmanr(column, residual).statistic)
                        for column in columns if np.ptp(column) and np.ptp(residual)), default=0.)
        candidates.append(dict(id=key, name=NAMES[key], signal=round(float(strength), 5)))
    return candidates


def planner_paths():
    return os.getenv("MAT_PLANNER_PYTHON"), os.getenv("MAT_PLANNER_MODEL")


@contextmanager
def chooser(mode):
    if mode == "signal":
        yield lambda ctx: max(ctx["options"], key=lambda item: item["signal"])["id"]
        return
    python, weights = planner_paths()
    if not python or not weights:
        raise RuntimeError("尚未设置课程模型服务。可切换到残差策略。")
    proc = subprocess.Popen([python, "-I", "-u", str(HERE / "planner.py"), weights],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8")
    def choose(ctx):
        proc.stdin.write(dump(ctx) + "\n")
        proc.stdin.flush()
        selected = proc.stdout.readline().strip()
        if selected not in [o["id"] for o in ctx["options"]]:
            raise RuntimeError("规划模型未返回有效候选，请检查推理环境。")
        return selected
    try:
        yield choose
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait()


def validate(band, rounds, mode):
    if (len(band) != 2 or not all(type(v) is int for v in band)
            or not 250 <= band[0] < band[1] <= 1000 or band[1]-band[0] < 25):
        raise ValueError("波段范围为 250–1000，宽度至少为 25。")
    if type(rounds) is not int or rounds not in (1, 2) or mode not in ("qwen", "signal"):
        raise ValueError("请选择 1 或 2 次追加实验及可用的规划方式。")


def run(band, rounds, mode, emit=print):
    validate(band, rounds, mode)
    start = time.monotonic()
    def log(title, detail, **data):
        emit(dict(title=title, detail=detail, elapsed=round(time.monotonic()-start, 1), **data))
    rows = d0()
    train, check, _ = split(rows, 0)
    y = targets(train, band)
    if not np.ptp(y):
        raise ValueError("所选波段的训练目标没有变化，请扩大范围。")
    folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(
        np.zeros(len(train)), [regions(r) for r in train]))
    log("读取公开样本", "按颗粒层数划分 557 条数据。457 条用于训练与选模，100 条留到最后。")
    trials = []
    best = None
    residual = None

    def evaluate(pool, policy, reason, origin, signals=None):
        nonlocal best, residual
        log("训练 · " + name(policy), reason, origin=origin, signals=signals or [])
        jobs = [pool.submit(train_fold, train, pair, policy, band) for pair in folds]
        matrix = np.zeros((len(train), 3))
        for job in jobs:
            idx, predictions = job.result()
            matrix[idx] = predictions
        weights = DEFAULT
        if policy:
            error = np.mean((matrix @ GRID.T - y[:, None])**2, axis=0)
            weights = GRID[error.argmin()]
        prediction = matrix @ weights
        score = scores(y, prediction)["mse"]
        kept = best is None or score < best["score"]
        trial = dict(name=name(policy), policy=list(policy), weights=dict(zip(KEYS, weights.tolist())),
                     score=score, kept=kept, origin=origin, reason=reason, signals=signals or [])
        trials.append(trial)
        change = "" if best is None else f'，比当前最优{("降低" if kept else "高出")} {abs(best["score"]-score):.2f}'
        if kept:
            best, residual = trial, y-prediction
        log("保留这版" if kept else "沿用上一版", f"三折验证误差 {score:.2f}{change}。", trial=trial)

    with ProcessPoolExecutor(max_workers=3, mp_context=get_context('spawn')) as pool, chooser(mode) as select:
        evaluate(pool, (), "用分层半径和掺杂浓度建立参考值。", "T00")
        evaluate(pool, ANCHOR, "加入各元素在颗粒中的总量和同层两种元素的共存程度，并重配三种预测器的权重。", "预设起点")
        remaining = ["interface", "radial"]
        for _ in range(rounds):
            opts = options(train, residual, remaining)
            history = [dict(name=t["name"], score=round(t["score"], 3), kept=t["kept"]) for t in trials]
            actor = "Qwen3-1.7B" if mode == "qwen" else "残差策略"
            if len(opts) > 1:
                log("选择下一项实验", "把前两轮的结果和候选特征的残差相关性交给 " + actor + "。", signals=opts)
                key = select(dict(band=list(band), history=history, options=opts))
            else:
                key, actor = remaining[0], "剩余候选"
            remaining.remove(key)
            detail = ("检查相邻的壳层里，不同元素隔着界面的分布。" if key == "interface"
                      else "检查元素更靠近核心还是外壳，以及分布有多分散。")
            policy = tuple(best["policy"]) + (key,)
            decision = (f"{actor} 选择先试{NAMES[key]}。" if len(opts) > 1 else
                        f"还剩一次实验机会，继续在当前最优方案上试{NAMES[key]}。")
            evaluate(pool, policy, decision + detail, actor, opts)

        log("锁定方案并复训", f'用 457 条数据重新拟合「{best["name"]}」，再对留出的 100 颗粒子预测。')
        items = [{"inputs": r["inputs"]} for r in check]
        base_job = pool.submit(model.fit, "MAT_05", train, (), band)
        fitted = model.fit("MAT_05", train, best["policy"], band)
        fitted["weights"] = best["weights"]
        baseline = np.array([p["target"] for p in model.predict(base_job.result(), items)])
        pred = np.array([p["target"] for p in model.predict(fitted, items)])
        observed = targets(check, band)
    before, after = scores(observed, baseline), scores(observed, pred)
    log("交付预测器", "可以修改新颗粒的配方，或下载预测表和可重新训练的 Python 文件。")
    cases = [dict(i=i+1, layers=regions(r), y=float(t), base=float(b), pred=float(p))
             for i, (r, t, b, p) in enumerate(zip(check, observed, baseline, pred))]
    return dict(band=list(band), mode=mode, rounds=rounds, best=best, trials=trials,
                elapsed=round(time.monotonic()-start, 1), before=before, after=after,
                cases=cases, model=export_model(fitted), source=solution(best, band))


def solution(best, band):
    # Preserve T00 signatures and the complete upstream MIT notice.
    notice = (ROOT / "LICENSE-Starter-Kit.txt").read_text(encoding="utf-8")
    source = (ROOT / "model.py").read_text(encoding="utf-8")
    source = (source[:source.index("def _label_target(")] + inspect.getsource(model._label_target)
              + "\n\n" + source[source.index("def _parse_inputs("):source.index("def fit(")]
              + inspect.getsource(model.fit) + "\n\n" + inspect.getsource(model.predict))
    return ("\n".join("# " + line for line in notice.splitlines()) + "\n" + source
            + "\n\n_train = fit\n\ndef fit(task, records):\n"
            + f"    fitted = _train(task, records, {best['policy']!r}, {tuple(band)!r})\n"
            + f"    fitted['weights'] = {best['weights']!r}\n    return fitted\n")


def html(result=None, qwen=False):
    template = (HERE / "workbench.html").read_text(encoding="utf-8")
    return (template.replace("<!--DESIGNER-->", (HERE / "designer.html").read_text(encoding="utf-8"))
            .replace("/*PREDICT*/", (HERE / "predict.js").read_text(encoding="utf-8"))
            .replace("/*QWEN*/false", dump(qwen))
            .replace("/*DELIVERY*/null", dump(result).replace("<", "\\u003c")))


def csv_text(cases):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["index", "layers", "target", "T00", "prediction", "abs_error"])
    for c in cases:
        writer.writerow([c["i"], c["layers"], c["y"], c["base"], c["pred"], abs(c["y"]-c["pred"])])
    return stream.getvalue()


def save(out, result):
    out.mkdir(parents=True, exist_ok=True)
    (out / "MAT_05.html").write_text(html(result), encoding="utf-8")
    (out / "solution.py").write_text(result["source"], encoding="utf-8")
    (out / "predictions.csv").write_bytes(csv_text(result["cases"]).encode("utf-8-sig"))
    info = {k: v for k, v in result.items() if k not in ("model", "cases", "source")}
    (out / "summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--band", type=int, nargs=2, default=[300, 450])
    cli.add_argument("--rounds", type=int, default=2)
    cli.add_argument("--mode", choices=["qwen", "signal"], default="signal")
    cli.add_argument("--output", type=Path, default=Path(".local/delivery"))
    args = cli.parse_args()
    result = run(args.band, args.rounds, args.mode, emit=lambda e: print(dump(e), flush=True))
    save(args.output, result)
    print(result["after"], args.output)
