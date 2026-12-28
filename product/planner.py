"""Use a local Qwen3 model to choose the next materials experiment.

The CLI reads one JSON context per line and writes one candidate ID per line.
Set CUDA_VISIBLE_DEVICES before starting it to select the assigned GPU.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
from string import ascii_uppercase
import sys


def _prompt(context: dict, labels: str) -> str:
    lo, hi = context["band"]
    history = [
        f'{step["name"]}：{step["score"]:.4f}，{"保留" if step["kept"] else "未保留"}'
        for step in context["history"]
    ]
    options = [
        f'{label}. {item["name"]}，残差相关性 {item["signal"]:.4f}'
        for label, item in zip(labels, context["options"], strict=True)
    ]
    return "\n".join([
        f"为 {lo}–{hi} nm 波段的材料性质预测选择下一项特征实验。",
        "目标是降低三折交叉验证的 MSE × 1000。分数越低越好。",
        "残差相关性是候选特征与当前模型残差的最大绝对 Spearman 相关系数。",
        "相关性越高，越可能补充模型尚未学到的信息，但不保证降低误差。",
        "已做实验（按时间顺序）：",
        *(history or ["暂无"]),
        "候选实验：",
        *options,
        f"结合实验结果和残差相关性，选择最可能降低误差的一项。只回答一个字母（{'、'.join(labels)}）。",
    ])


class Planner:
    """Score only the valid single-token labels, without generating free text."""

    def __init__(self, model_dir: str | Path):
        path = Path(model_dir).expanduser().resolve(strict=True)
        cache = path.parent / "cache"
        for key, folder in (
            ("HF_HOME", "hf"),
            ("HF_HUB_CACHE", "hf/hub"),
            ("TORCH_HOME", "torch"),
            ("TRITON_CACHE_DIR", "triton"),
            ("CUDA_CACHE_PATH", "cuda"),
            ("XDG_CACHE_HOME", ""),
        ):
            os.environ[key] = str(cache / folder)

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        settings = dict(local_files_only=True, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(path, **settings)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, **settings, use_safetensors=True, dtype="auto",
        ).to(self.device).eval()
        self.label_ids = []
        for label in ascii_uppercase:
            tokens = self.tokenizer.encode(label, add_special_tokens=False)
            if len(tokens) != 1:
                raise ValueError(f"Expected a single token for {label}")
            self.label_ids.append(tokens[0])

    def choose(self, context: dict) -> str:
        import torch

        options = context["options"]
        count = len(options)
        if not 1 <= count <= len(self.label_ids):
            raise ValueError("Expected 1 to 26 candidate experiments")
        labels = ascii_uppercase[:count]
        messages = [{"role": "user", "content": _prompt(context, labels)}]
        inputs = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_tensors="pt", return_dict=True,
        ).to(self.device)
        with torch.inference_mode():
            out = self.model(**inputs, use_cache=False, logits_to_keep=1)
            scores = out.logits[0, -1, self.label_ids[:count]]
            index = scores.argmax().item()
        return options[index]["id"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        planner = Planner(args.model_dir)
    for line in sys.stdin:
        if line.strip():
            with redirect_stdout(sys.stderr):
                selected = planner.choose(json.loads(line))
            print(selected, flush=True)


if __name__ == "__main__":
    main()
