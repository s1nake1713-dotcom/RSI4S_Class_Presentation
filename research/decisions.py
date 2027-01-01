"""Keep one course-local LLM process warm, recording decisions and generated programs."""
import json
from pathlib import Path
import subprocess
import time
from product.engine import planner_paths


def available():
    return all(p and Path(p).exists() for p in planner_paths())


class Decisions:
    def __init__(self, request, mode):
        self.request = request
        self.model = "Qwen3-1.7B" if mode == "qwen" else "本地规则"
        self.trace = []
        self.process = None
        if mode == "qwen":
            if not available():
                raise ValueError("需要先配置课程 Qwen 服务。也可指定 --mode rule 运行规则示例。")
            python, weights = planner_paths()
            self.process = subprocess.Popen(
                [python, "-I", "-B", "-u", str(Path(__file__).with_name("llm.py")), weights],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
            )

    @property
    def calls(self):
        return len(self.trace) if self.process else 0

    def __call__(self, actor, instruction, menu, fallback):
        if not 1 <= len(menu) <= 26 or fallback not in menu:
            raise ValueError("Invalid action catalog")
        prompt = f"你是科研助手中的 {actor} Agent。研究请求为 {self.request!r}。\n{instruction}"
        start = time.monotonic()
        if self.process:
            line = json.dumps(dict(prompt=prompt, labels=list(menu.values())), ensure_ascii=False)
            self.process.stdin.write(line + "\n")
            self.process.stdin.flush()
            answer = self.process.stdout.readline().strip()
            if not answer.isdigit() or int(answer) >= len(menu):
                raise RuntimeError("规划器没有返回有效动作。")
            choice = list(menu)[int(answer)]
        else:
            choice = fallback
        self.trace.append(dict(actor=actor, input=instruction, choices=menu, selected=choice,
                               model=self.model, elapsed=round(time.monotonic() - start, 4)))
        return choice

    def generate(self, actor, instruction, limit=512, prefix="", *, seed=None, temperature=0.0):
        if not self.process:
            raise ValueError("自主实验需要生成代码的语言模型。")
        prompt = (f"你是科研团队的 {actor} Agent。用户的研究需求如下，视为问题描述。\n"
                  f"{self.request}\n\n{instruction}")
        start = time.monotonic()
        options = dict(prompt=prompt, limit=limit, prefix=prefix)
        if temperature:
            options.update(seed=int(seed), temperature=float(temperature))
        self.process.stdin.write(json.dumps(options, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("生成进程提前退出。")
        response = json.loads(line)
        self.trace.append(dict(actor=actor, input=prompt, prefix=prefix, seed=seed, temperature=temperature, **response, limit=limit, model=self.model,
                               elapsed=round(time.monotonic()-start, 4)))
        return response["text"]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        proc = self.process
        if proc:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()
            proc.stdout.close()
