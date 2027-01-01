"""Local model worker for intent classification and open-ended research code."""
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


def generate(planner, context):
    import torch
    chat = [{"role": "user", "content": context["prompt"]}]
    prefix = context.get("prefix", "")
    formatted = planner.tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = planner.tokenizer(formatted + prefix, return_tensors="pt",
                               add_special_tokens=False).to(planner.device)
    temperature = float(context.get("temperature", 0.0))
    if temperature:
        torch.manual_seed(int(context["seed"]))
    with torch.inference_mode():
        ids = planner.model.generate(**inputs, max_new_tokens=context["limit"],
                                     do_sample=bool(temperature), temperature=temperature or 1.,
                                     top_p=.94 if temperature else 1., top_k=50,
                                     pad_token_id=planner.tokenizer.eos_token_id, use_cache=True)
        generated = ids[0, inputs.input_ids.shape[1]:]
    text = prefix + planner.tokenizer.decode(generated, skip_special_tokens=True)
    return dict(text=text.strip(), tokens=len(generated))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    with redirect_stdout(sys.stderr):
        from product.planner import Planner
        backend = Planner(sys.argv[1])
    for line in sys.stdin:
        context = json.loads(line)
        with redirect_stdout(sys.stderr):
            answer = decide(backend, context) if "labels" in context else generate(backend, context)
        print(json.dumps(answer, ensure_ascii=False), flush=True)
