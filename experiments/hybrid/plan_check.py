"""A separate, matched rerun changing only the format and wording of M00."""
import argparse
from pathlib import Path
import sys

from experiments.starter import run as starter
from experiments.ablation.design import HEADER
from . import run, score
from .design import Graph

PROMPT = HEADER + """你是 Meta Agent。用给定的材料特征含义和初始误差制定研究计划。
hypothesis_a 与 hypothesis_b 分别写一句可检验的假设。每句须指出不同的候选特征、
可能影响发光的原因、加入后验证误差会怎样变化。不要复述字段说明或编造结果。
instruction 写一句具体的验证指令，说明要用什么实验现象判断假设成立与否。
候选的最终选择交给 Task。{inputs}"""


class PlannedGraph(Graph):
    def initial(self):
        if not hasattr(self, "instruction"):
            hypothesis = self.ask("baseline", "T00", starter.TASK,
                                  dict(stage="T00", history=[], candidates={},
                                       instruction="评估初始模型，记录可检验的预期。"),
                                  starter.tool("evaluate", "登记初始实验", add=["baseline"],
                                               hypothesis="可检验的预测"))
            current = self.get("base")
            plan = self.ask("plan", "M00", PROMPT,
                dict(groups=starter.OPTIONS, hypothesis=hypothesis["hypothesis"],
                     signals=current["signals"], mse=current["mse"]),
                starter.tool("revise_task", "为下轮实验提出可区分的预测",
                             hypothesis_a="结合结构与误差方向写出第一种预测",
                             hypothesis_b="针对另一特征写出不同的预测",
                             instruction="怎样利用训练折上的结果判断这两种预测"))
            self.instruction = "\n".join(plan[k] for k in ("hypothesis_a", "hypothesis_b", "instruction"))
        return self.instruction


base_definition = run.definition


def definition(root):
    plan = base_definition(root)
    for name in ("plan_check.py", "plan_check.md"):
        plan["code"]["hybrid/" + name] = run.tr.digest(run.HERE/name)
    return plan


def main():
    # Bind the same variant in both CLI entry points, without editing the original
    # experiment's hashed sources or mixing any runs. This process handles one job.
    if sys.argv[1:2] not in (["run"], ["score"]):
        raise SystemExit("usage: python -m experiments.hybrid.plan_check {run,score} ...")
    command = sys.argv.pop(1)
    run.Graph = score.Graph = PlannedGraph
    run.definition = score.definition = definition
    if command == "run":
        run.main()
        return
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--kit", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8)
    score.score(cli.parse_args())


if __name__ == "__main__":
    main()
