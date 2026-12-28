"""A single local planner process serves all constrained agent decisions in a run."""
from contextlib import redirect_stdout
from pathlib import Path
from string import ascii_uppercase
import json
import sys


def decide(planner, context):
    import torch
    choices = context["labels"]
    letters = ascii_uppercase[:len(choices)]
    menu = "\n".join(f"{letter}. {label}" for letter, label in zip(letters, choices, strict=True))
    message = (context["prompt"] + "\n" + menu + "\n只选一项，直接回答选项的大写字母。")
    chat = [{"role": "user", "content": message}]
    inputs = planner.tokenizer.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_tensors="pt", return_dict=True,
    ).to(planner.device)
    with torch.inference_mode():
        logits = planner.model(**inputs, use_cache=False, logits_to_keep=1).logits
        scores = logits[0, -1, planner.label_ids[:len(choices)]]
        return int(scores.argmax().item())


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    with redirect_stdout(sys.stderr):
        from product.planner import Planner
        backend = Planner(sys.argv[1])
    for line in sys.stdin:
        index = decide(backend, json.loads(line))
        print(index, flush=True)
