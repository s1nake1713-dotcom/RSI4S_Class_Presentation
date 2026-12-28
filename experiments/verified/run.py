"""One fresh arm at a time, up to five disjoint LLM conversations in a GPU batch."""
import argparse
from concurrent.futures import ThreadPoolExecutor, Future
from itertools import combinations
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import time
import traceback

from experiments.starter import run as old
from experiments.starter.bridge import call
from experiments.starter.audit import sources, KIT
from .training import SEEDS, OPTIONS, ANCHOR, digest, read, save, key, policy
from .verify import Verifier, options

ARMS = ("original", "cell", "enhanced", "rule")
HERE = Path(__file__).resolve().parent
COMMON = """MAT_05。根据纳米颗粒结构预测 300 < |x| < 450 波段的 log10(100+发光强度)。
只有 457 条训练记录可用。分数为训练折外 MSE × 1000，越低越好。同一验证器配对比较候选和当前模型。
增益必须超过配对标准差的一半，MAE×100 的退化不得大于 1.5，重拟合后必须通过结构一致性检查。
工具只接受一个 <json> 包裹的 JSON 对象，恰含 tool_name 和 tool_input，参数须严格符合 schema，解释用简短中文。
"""
EXTRA = """还要检查各结构区域数的误差。若持续退化或优势微弱，将增加两次配对检验。最终与固定的 loading+overlap 方案直接对照。
"""
EXECUTOR = """你是 Task Agent。针对当前预测偏差，按研究指令选择两个不同的备选模型分别测试。
edits 给出每个字母对应的完整特征集，base 是起点。最多两组，已有两组时改为替换其中一组。
pair 必须填工具给出的一个双字母代码，代表同时试两个方案。hypothesis 简述各自想检验的差异。不编造分数。
"""
START = """你是 Meta Agent。使用当前模型的诊断，给 Task 一条具体研究指令，建议比较两个机制。signals 是特征与折外预测残差最大绝对 Spearman 相关。
"""
REVISION = """你是 Meta Agent。看完本轮两项实验和可能的组合复验，从 eligible 选择下一轮起点。
rejected_for 非空的改动被拒绝。根据失败记录和剩余诊断给下一轮一个具体的对比实验指令。artifact 只能是允许的特征集名称。
"""
FINAL = """你是 Meta Agent。研究结束，只能从 eligible 里选最终的完整特征集，解释取舍。不可改写验证条件。必须填写工具允许的 artifact。
"""


def call_model(folder, stage, prompt, data, api, args, request, calls):
    role = "task" if stage.startswith("T") else "meta"
    for attempt in range(2):
        prefix = stage + ("-format-retry" if attempt else "")
        def logged(messages):
            msg = folder / (prefix + ".request.json")
            ans = folder / (prefix + ".reply.json")
            save(msg, messages)
            reply = request(messages)
            save(ans, reply)
            calls.append(dict(stage=stage, attempt=attempt, role=role, prompt_sha=digest(msg),
                              reply_sha=digest(ans), **{k:v for k,v in reply.items() if k != "text"}))
            if not reply["complete"]:
                raise ValueError("Token limit")
            return reply["text"]
        try:
            adjusted = prompt
            if attempt:
                adjusted = "上一次调用未通过格式检查。严格使用工具中的枚举值和字段，重发一条完整调用。\n" + prompt
            out = call(args.kit,role,stage,adjusted,data,api,logged)
            if any(not isinstance(v,str) or not v.strip() for v in out.values()):
                raise ValueError("Invalid argument")
            save(folder / (stage + ".action.json"),out)
            return out
        except (TypeError, KeyError, ValueError) as exc:
            save(folder / (prefix + ".invalid.json"), dict(error=type(exc).__name__))
            if attempt:
                raise


def original(v, ask):
    # Same instructions, role inputs, candidate order and scoring as starter.run --feedback meta.
    records, history, selected = [], [], []
    for i in range(3):
        stage = f"T0{i}"
        available = {k:desc for k,desc in old.OPTIONS.items() if k not in selected}
        instruction = "评估初始模型，记录可检验的预期。"
        if i:
            meta = f"M0{i-1}"
            feedback = dict(stage=meta, history=records, candidates=available, diagnostic={
                "definition": "各候选组内，单项特征与上一轮训练折外残差的最大绝对 Spearman 相关系数。相关性不保证误差下降。",
                "values": row["signals"]})
            change = ask(meta, old.META, feedback, old.tool("revise_task", "修改下一轮研究指令",
                         instruction="给下一轮的具体实验建议", basis="实测依据与局限"))
            instruction = change["instruction"]
        step = ask(stage, old.TASK, dict(stage=stage, history=records, candidates=available if i else {},
                                         instruction=instruction),
                   old.tool("evaluate","按选择训练并做三折验证", add=list(available) if i else ["baseline"],
                            hypothesis="实验前的可检验预测与依据"))
        if i:
            selected.append(step["add"])
        cur = key(selected)
        history.append(cur)
        row = v.rows(cur)[0]
        records.append(dict(id=stage, enabled_features=list(policy(cur)),hypothesis=step["hypothesis"],
                            oof_mse_x1000=row["mse"]))
    ids = [r["id"] for r in records]
    res = ask("F", old.FINAL, dict(stage="F",history=records),
              old.tool("finish_experiment","从三个已评估模型选择一份",artifact=ids,reason="选择原因及限制"))
    return history, history[ids.index(res["artifact"])], records


def controlled(v, ask, automatic):
    header = COMMON + (EXTRA if v.enhanced else "")
    def instruction(text):
        return header + text + "{inputs}"
    if not automatic:
        initial = ask("T00",old.TASK,dict(stage="T00",history=[],candidates={},
                      instruction="评估初始模型，记录可检验的预期。"),
                      old.tool("evaluate","按选择训练并做三折验证",add=["baseline"],
                               hypothesis="实验前的可检验预测与依据"))
    parent = "base"
    history, memory = [parent], []
    starter = v.rows(parent)[0]
    if not automatic:
        change = ask("M00",instruction(START),dict(stage="M00", model=parent, candidates=old.OPTIONS,
                     hypothesis=initial["hypothesis"], mse=v.mse(parent), signals=starter["signals"]),
                     old.tool("revise_task","修改下一轮研究指令",instruction="给下一轮的具体实验建议",
                              basis="实测依据与局限"))
    for i in (1,2):
        stage = f"T0{i}"
        edits = options(parent)
        choices = ["".join(pair) for pair in combinations(edits,2)]
        signals = v.rows(parent)[0]["signals"]
        if automatic:
            # Rank a substitution by new residual signal; for ties keep the strongest initial feature.
            def rank(code):
                parts = policy(edits[code])
                added = next(k for k in parts if k not in policy(parent))
                return (-signals[added], -sum(starter["signals"][k] for k in parts),code)
            pair = sorted(edits,key=rank)[:2]
        else:
            task = ask(stage,instruction(EXECUTOR),dict(stage=stage,parent=parent,groups=old.OPTIONS,
                       instruction=change["instruction"],edits=edits,history=memory),
                       old.tool("evaluate_pair","选择两个备选实验",pair=choices,hypothesis="两个实验各自的预期与依据"))
            pair = task["pair"]
        report = v.evaluate(parent, [edits[k] for k in pair], stage)
        allowed = list(report["eligible"])
        if not automatic:
            report["hypothesis"] = task["hypothesis"]
        memory.append(report)
        if automatic:
            parent = min(allowed,key=v.mse)
        elif i == 1:
            change = ask("M01",instruction(REVISION),dict(stage="M01",previous_instruction=change["instruction"],
                         report=report, groups=old.OPTIONS,
                         signals={a:v.rows(a)[0]["signals"] for a in allowed}),
                         old.tool("revise_task","选择通过验收的起点并安排下一轮",
                                  artifact=allowed,instruction="后续对比指令",basis="验收结果与失败原因"))
            parent = change["artifact"]
        else:
            decision = ask("F",instruction(FINAL),dict(stage="F",history=memory,eligible=report["eligible"]),
                           old.tool("finish_experiment","选择最终通过验收的配置",artifact=allowed,reason="选择原因及限制"))
            parent = decision["artifact"]
        if parent not in allowed:
            raise ValueError("Unverified choice")
        report["selected"] = parent
        history.append(parent)
    return history, parent, memory

def run_seed(args, seed, queue):
    t = time.monotonic()
    folder = args.root/"arms"/args.arm/str(seed)
    calls = []
    def request(messages):
        result = Future()
        queue.put((seed, messages, result))
        return result.result(timeout=900)

    def ask(stage,prompt,data,api):
        return call_model(folder,stage,prompt,data,api,args,request,calls)

    try:
        folder.mkdir(parents=True,exist_ok=False)
        v = Verifier(args.root,seed,args.arm in ("enhanced","rule"))
        if args.arm == "original":
            history, choice, evidence = original(v,ask)
        else:
            history, choice, evidence = controlled(v,ask,args.arm=="rule")
        cost = v.finish(folder)
        save(folder/"frozen.json",dict(seed=seed,arm=args.arm,split=v.split,choice=choice,
             history=history, evidence=evidence,calls=calls,cost=cost,seconds=round(time.monotonic()-t,2)))
        print(seed,history,choice,cost,flush=True)
    except Exception as exc:
        traceback.print_exc()
        if not (folder/"frozen.json").exists():
            save(folder/"failure.json",dict(seed=seed,arm=args.arm,error=type(exc).__name__,calls=calls))
    finally:
        queue.put((seed,None,None))


def serve(args, proc):
    queue = Queue()
    with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
        work = [pool.submit(run_seed,args,s,queue) for s in SEEDS]
        active = set(SEEDS)
        pending = {}
        while active:
            seed,msg,future = queue.get(timeout=1500)
            if msg is None:
                active.remove(seed)
            else:
                pending[seed]=(msg,future)
            if active and pending.keys()==active:
                items = [pending[i] for i in sorted(active)]
                try:
                    proc.stdin.write(old.compact([r[0] for r in items])+"\n")
                    proc.stdin.flush()
                    replies = json.loads(proc.stdout.readline())
                    if len(replies) != len(items):
                        raise ValueError("Incomplete batch")
                    for (_, future), reply in zip(items,replies):
                        future.set_result(reply)
                    print("batch",sorted(active),"tokens",[r["output_tokens"] for r in replies],flush=True)
                except Exception as exc:
                    for _, future in items:
                        if not future.done():
                            future.set_exception(exc)
                pending.clear()
        for f in work:
            f.result()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=ARMS, required=True)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--kit",type=Path,required=True)
    cli.add_argument("--infer-python")
    cli.add_argument("--weights",type=Path)
    args = cli.parse_args()
    sources(args.kit)
    base = args.root/"arms"/args.arm
    if base.exists():
        raise FileExistsError(base)
    inputs = read(args.root/"train"/"inputs.json")
    for file, sha in inputs["sources"].items():
        if digest(HERE/file if file=="training.py" else old.demo.ROOT/file) != sha:
            raise ValueError("Cache version mismatch")
    code = {p.name:digest(p) for p in [HERE / (n+".py") for n in
            ("run","training","verify","refit","batch_qwen","score")]}
    save(base/"plan.json",dict(arm=args.arm,seeds=SEEDS,code=code,kit=KIT,inputs=inputs,
                              starter={p.name:digest(p) for p in (HERE.parent/"starter").glob("*.py")}))
    if args.arm=="rule":
        serve(args,None)
    else:
        cmd = [args.infer_python, "-B","-u","-m","experiments.verified.batch_qwen",str(args.weights)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE,stdout=subprocess.PIPE,encoding="utf8",
                              env={**os.environ,"HF_HUB_OFFLINE":"1"}) as proc:
            try:
                backend=json.loads(proc.stdout.readline())
                save(base/"backend.json",backend)
                print(backend,flush=True)
                serve(args,proc)
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.terminate()
    print("DONE",args.arm,flush=True)


if __name__=="__main__":
    main()
