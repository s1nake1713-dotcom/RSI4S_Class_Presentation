"""Isolated, local-only Qwen inference process. Receives only the entry's messages."""
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    weights = Path(sys.argv[1])
    meta = weights / "verified.json"
    version = json.loads(meta.read_text()) if meta.exists() else {}
    torch.manual_seed(0)
    if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 21 * 1024**3:
        raise RuntimeError("Select one GPU with at least 21 GiB available")
    torch.cuda.set_per_process_memory_fraction(0.65, device=0)
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        weights, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda:0").eval()
    print(json.dumps(dict(model=version.get("repo", model.config.model_type),
                          revision=version.get("revision"), torch=torch.__version__,
                          transformers=transformers.__version__, dtype="bfloat16",
                          thinking=False, do_sample=False, max_new_tokens=512)), flush=True)
    for line in sys.stdin:
        start = perf_counter()
        messages = json.loads(line)
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        n = encoded["input_ids"].shape[-1]
        if n > 8192:
            raise ValueError("Unexpected input length")
        with torch.inference_mode():
            out = model.generate(**encoded, do_sample=False, max_new_tokens=512,
                                 pad_token_id=tokenizer.eos_token_id)
        tokens = out[0, n:].tolist()
        response = tokenizer.decode(tokens, skip_special_tokens=True)
        print(json.dumps(dict(text=response, input_tokens=n, output_tokens=len(tokens),
                              complete=tokens[-1] == tokenizer.eos_token_id,
                              seconds=round(perf_counter() - start, 3)), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
