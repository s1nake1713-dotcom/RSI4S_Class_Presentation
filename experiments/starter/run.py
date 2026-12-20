"""Run a bounded MAT_05 pilot with the Starter Kit's two agent entry points."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import demo
from .audit import KIT, sources
from .bridge import call

GOAL = """MAT_05。根据上转换纳米颗粒的半径、分层结构和各层掺杂情况，预测波段 300 < |x| < 450 上的 log10(100 + 发光强度总和)。
训练集 457 条。用相同三折的折外 MSE × 1000 评价，越低越好。另有 100 条留出，研究期间不可见。
初始模型已含壳层半径、体积、元素浓度和全局结构统计。回归器是三种树回归器的固定加权集成。
所有实验只能用现有训练数据。T00 测量起点。T01 和 T02 各允许新增一组特征，旧组保留。之后从三份记录中选出一份。
严格用一个 <json> 包裹的工具调用回答，只含 tool_name 和 tool_input 两个字段。工具参数名必须和给定 schema 完全一致。文字参数用简短中文。不要输出额外解释。
"""
OPTIONS = {
    "loading": "按壳层体积计算各元素用量总和与单层最大值",
    "overlap": "同层两种元素浓度乘积按体积加权的总和与最大值",
    "interface": "相邻层两元素交互按界面面积加权的总和与最大值",
    "radial": "各元素的相对径向位置均值与离散程度",
}
TASK = GOAL + """你是 Task Agent。按本轮研究指令提出一个可检验判断，并调用 evaluate 执行本轮唯一一次评估。
T00 只测原始模型。后继轮次由你自己决定新增组，写出预期相对上轮的误差方向和材料依据。不要编造测量结果。
{inputs}"""
META = GOAL + """你是 Meta Agent。阅读已完成实验的判断和实测结果。调用 revise_task，给下一轮 Task 写一条可执行的研究指令，并说明其根据。
仅可要求一次新增一组的实验。不能直接代替 Task 提交模型或读取留出分。当前判断缺少证据时请明说。
{inputs}"""
FINAL = GOAL + """你是最终选模的 Meta Agent。研究已结束。只能从以下已完成的模型中选一份，用 finish_experiment 提交记录编号和依据。你没有新的训练机会。
{inputs}"""


def tool(name, description, **spec):
    fields = {k: dict(type="string", **({"enum": v} if isinstance(v, list) else {"description": v}))
              for k, v in spec.items()}
    schema = dict(type="object", properties=fields, required=list(fields))
    return dict(name=name, description=description, input_schema=schema)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compact(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@contextmanager
def inference(args):
    cmd = [args.infer_python, "-B", "-u", "-m", "experiments.starter.qwen", str(args.weights)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          encoding="utf-8", env={**os.environ, "HF_HUB_OFFLINE": "1"}) as proc:
        try:
            header = json.loads(proc.stdout.readline())
            demo.save(args.out / "backend.json", header)
            print(header, flush=True)

            def generate(messages):
                proc.stdin.write(compact(messages) + "\n")
                proc.stdin.flush()
                reply = json.loads(proc.stdout.readline())
                return reply
            yield generate
        finally:
            proc.stdin.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.terminate()


def run(args):
    root = args.out
    sources(args.kit)
    train, held, split_hash = demo.split(demo.d0(), args.seed)
    folds = list(demo.StratifiedKFold(n_splits=3, shuffle=True, random_state=args.seed).split(
        demo.np.zeros(len(train)), [demo.regions(r) for r in train]))
    scripts = [Path(__file__).with_name(k + ".py") for k in ("run", "audit", "bridge", "qwen")]
    scripts.extend(demo.ROOT / k for k in ("model.py", "demo.py", "public_data.py"))
    plan = dict(seed=args.seed, holdout_sha256=split_hash, train=len(train), holdout=len(held),
                acquired=0, dataset_sha256=demo.DATABASE_HASH, kit=KIT,
                files={p.name: digest(p) for p in scripts}, sklearn=demo.sklearn.__version__,
                feedback=args.feedback, task_rounds=3, decision_budget=6, fixed_meta=True)
    demo.save(root / "plan.json", plan)
    start = perf_counter()
    records, paths, turns = [], {}, []
    with inference(args) as generate:
        def ask(role, stage, prompt, data, api):
            def logged(messages):
                request = dict(stage=stage, role=role, messages=messages)
                demo.save(root / f"{stage}.request.json", request)
                reply = generate(messages)
                demo.save(root / f"{stage}.reply.json", reply)
                if not reply["complete"]:
                    raise ValueError("Truncated response")
                turns.append(dict(stage=stage, role=role,
                                  request=digest(root / f"{stage}.request.json"),
                                  response=digest(root / f"{stage}.reply.json"),
                                  **{k: reply[k] for k in ("input_tokens", "output_tokens", "seconds")}))
                return reply["text"]
            req = call(args.kit, role, stage, prompt, dict(stage=stage, **data), api, logged)
            if any(not v.strip() for v in req.values()):
                raise ValueError("Empty tool argument")
            demo.save(root / f"{stage}.action.json", req)
            print(stage, compact(req), flush=True)
            return req

        policy, change = [], None
        for i in range(3):
            task = f"T0{i}"
            remain = [k for k in OPTIONS if k not in policy]
            available = {k: OPTIONS[k] for k in remain}
            instruction = "评估初始模型，记录可检验的预期。"
            if i:
                meta = f"M0{i-1}"
                feedback = dict(history=records, candidates=available)
                if args.feedback == "meta":
                    feedback["diagnostic"] = {
                        "definition": "各候选组内，单项特征与上一轮训练折外残差的最大绝对 Spearman 相关系数。相关性不保证误差下降。",
                        "values": signals,
                    }
                change = ask("meta", meta, META,
                             feedback,
                             tool("revise_task", "修改下一轮研究指令",
                                  instruction="给下一轮的具体实验建议", basis="实测依据与局限"))
                file = root / f"{task}.instruction.json"
                demo.save(file, dict(parent=records[-1]["id"], instruction=change["instruction"]))
                instruction = json.loads(file.read_text(encoding="utf8"))["instruction"]
                if instruction != change["instruction"]:
                    raise ValueError("Task revision did not load")
            decision = ask("task", task, TASK, dict(history=records, candidates=available if i else {},
                                                     instruction=instruction),
                           tool("evaluate", "按选择训练并做三折验证", add=remain if i else ["baseline"],
                                hypothesis="实验前的可检验预测与依据"))
            if i:
                policy.append(decision["add"])
            config = root / f"{task}.json"
            ordered = [k for k in OPTIONS if k in policy]
            demo.save(config, dict(enabled_features=ordered))
            if demo.load_task(config) != ordered:
                raise ValueError("Configuration not loaded")
            (error, signals), cached = demo.diagnose(train, folds, config, {})
            if cached or not demo.np.isfinite(error):
                raise ValueError("No fresh finite score")
            row = dict(id=task, enabled_features=ordered, hypothesis=decision["hypothesis"],
                       oof_mse_x1000=error)
            records.append(row)
            paths[task] = config
            print(task, "OOF", error, flush=True)
            demo.save(root / "training.json", records)
        final = ask("meta", "F", FINAL, dict(history=records),
                    tool("finish_experiment", "从三个已评估模型选择一份",
                         artifact=list(paths), reason="选择原因及限制"))
        frozen = dict(choice=final["artifact"], evidence=records,
                      config_sha256={k: digest(v) for k, v in paths.items()}, calls=turns)
        demo.save(root / "frozen.json", frozen)

    # No holdout values are calculated until the final choice is frozen and the LLM has exited.
    scores = {}
    for stage, config in paths.items():
        if digest(config) != frozen["config_sha256"][stage]:
            raise ValueError("Configuration changed after selection")
        preds = demo.task(train, [dict(inputs=r["inputs"]) for r in held], config)
        scores[stage] = float(1000 * demo.np.mean((demo.truth(held) - preds)**2))
    result = dict(choice=final["artifact"], holdout_mse_x1000=scores, selected=scores[final["artifact"]],
                  seconds=round(perf_counter() - start, 2), calls=len(turns), ensemble_fits=12)
    demo.save(root / "result.json", result)
    print(compact(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--infer-python", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--feedback", choices=("score", "meta"), default="score")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    try:
        run(args)
    except Exception as exc:
        demo.save(args.out / "failure.json", dict(error=type(exc).__name__))
        raise
