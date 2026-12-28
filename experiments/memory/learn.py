"""One offline Meta call per source split. Replay it before every target run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from experiments.hybrid.run import call_model, require, starter, tr, sources
from .source import SEEDS, archives

PROMPT = """你是材料研究项目的 Meta Agent。旧任务用颗粒分层结构和掺杂特征预测 300 < |x| < 450 的 log10(100 + 发光强度总和)。
records 只列旧任务未通过的实验。parent 是原模型，feature 是单独新增的特征，model 是新模型。
gain 为七次配对验证的 MSE×1000 平均下降量，sd 为其标准差。failures 的 gain 表示下降量不超过半个标准差，
mae 表示 MAE×100 增量超过 1.5，region_k 表示 k 层组误差增加超过 10% 且至少六次变差，refit 表示重拟合失败。
为另一波段的研究写一条可复用经验。按父模型和失败证据归纳，区分平均变好但风险大与平均变差。
只依据给出的观测，不推测未记录的实验成功，不笼统封禁某特征。说明在何种新证据下值得复试。
用简短中文调用 summarize_history 一次，严格用一个 <json> 包裹，只含 tool_name 和 tool_input。{inputs}"""


def one(folder, args, row, request, attempts):
    api = starter.tool("summarize_history", "将旧失败整理为有条件的经验",
                       lessons="写出具体父模型、特征英文名和触发拒绝的证据",
                       limits="说明证据适用范围和未知项", plan="为新任务制定可检验的选择与复试条件")
    action = call_model(folder, "M00", PROMPT, dict(features=starter.OPTIONS, records=row["failures"]),
                        api, args, request, attempts)
    return dict(**row, lesson=action, attempts=attempts)


def check_backend(b):
    require(b["model"] == "Qwen/Qwen3-8B" and b["revision"] == "b968826d9c46dd6066d109eabc6255188de91218"
            and b["max_new_tokens"] == 512 and b["dtype"] == "bfloat16"
            and not b["do_sample"] and not b["thinking"], "Unexpected model")


def verify(args):
    sources(args.kit)
    folder = args.root/"memory"
    lock = tr.read(folder/"locked.json")
    check_backend(lock["backend"])
    require(len(lock["seeds"]) == len(SEEDS), "Missing lessons")
    for row, expected in zip(archives(), lock["seeds"], strict=True):
        original = folder/str(row["seed"])
        attempts = []

        def recorded(messages):
            prefix = "M00-format-retry" if attempts else "M00"
            require(tr.read(original/(prefix+".request.json")) == messages, "Source leakage")
            reply = tr.read(original/(prefix+".reply.json"))
            require(set(reply) == {"text", "input_tokens", "output_tokens", "seconds", "complete"}
                    and 0 < reply["input_tokens"] <= 8192 and 0 < reply["output_tokens"] <= 512,
                    "Unexpected source reply")
            return reply

        with TemporaryDirectory() as temp:
            require(one(Path(temp), args, row, recorded, attempts) == expected, "Memory changed")
            require({p.name:tr.digest(p) for p in Path(temp).iterdir()} ==
                    {p.name:tr.digest(p) for p in original.iterdir()}, "Source artifacts changed")
    return lock


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--kit", type=Path, required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--infer-python", required=True)
    args = cli.parse_args()
    sources(args.kit)
    rows = archives()
    folder = args.root/"memory"
    require(not (args.root/"train").exists(), "Expected a new run")
    folder.mkdir(parents=True)
    cmd = [args.infer_python, "-B", "-u", "-m", "experiments.verified.batch_qwen", str(args.weights)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          encoding="utf-8", env={**os.environ, "HF_HUB_OFFLINE":"1"}) as proc:
        try:
            backend = json.loads(proc.stdout.readline())
            check_backend(backend)

            def request(messages):
                proc.stdin.write(starter.compact([messages])+"\n")
                proc.stdin.flush()
                reply, = json.loads(proc.stdout.readline())
                return reply

            seeds = []
            for row in rows:
                dest = folder/str(row["seed"])
                dest.mkdir()
                result = one(dest, args, row, request, [])
                seeds.append(result)
                print("Meta", row["seed"], "failures", len(row["failures"]), "generations", len(result["attempts"]))
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=12)
            except subprocess.TimeoutExpired:
                proc.terminate()
    tr.save(folder/"locked.json", dict(backend=backend, seeds=seeds))
    verify(args)
    print("Locked", tr.digest(folder/"locked.json"))


if __name__ == "__main__":
    main()
