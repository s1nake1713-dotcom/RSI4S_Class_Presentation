"""Offline Qwen worker. One JSON array of independent conversations per stdin line."""
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
from time import perf_counter


LIMIT = 512


def emit(stream, value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), file=stream, flush=True)


def split_reply(tokenizer, ids, stops, n):
    end = next((i + 1 for i, token in enumerate(ids) if token in stops), None)
    # Rows that finish early contain trailing padding until the last row finishes.
    tokens = ids[:end]
    return dict(text=tokenizer.decode(tokens, skip_special_tokens=True),
                input_tokens=n, output_tokens=len(tokens),
                complete=end is not None and end < LIMIT)


def main(stream):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    weights = Path(sys.argv[1])
    if not weights.is_dir():
        raise ValueError("Expected a local model directory")
    meta = weights / "verified.json"
    version = json.loads(meta.read_text(encoding="utf8")) if meta.exists() else {}
    torch.manual_seed(0)
    if torch.cuda.device_count() != 1 or torch.cuda.mem_get_info()[0] < 21 * 1024**3:
        raise RuntimeError("Select one GPU with at least 21 GiB available")
    torch.cuda.set_per_process_memory_fraction(0.65, device=0)
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        weights, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda:0").eval()
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos)
    if not stops or tokenizer.pad_token_id is None:
        raise ValueError("Missing stop or padding token")
    emit(stream, dict(model=version.get("repo", model.config.model_type),
                      revision=version.get("revision"), torch=torch.__version__,
                      transformers=transformers.__version__, dtype="bfloat16",
                      thinking=False, do_sample=False, max_new_tokens=LIMIT,
                      padding="left", max_batch_size=5, seconds_basis="batch_elapsed_divided_by_size"))
    for line in sys.stdin:
        start = perf_counter()
        batch = json.loads(line)
        if not isinstance(batch, list) or not 1 <= len(batch) <= 5:
            raise ValueError("Expected one to five conversations")
        if any(not isinstance(chat, list) or not chat or
               not all(isinstance(m, dict) for m in chat) for chat in batch):
            raise ValueError("Expected nonempty message lists")
        prompts = [tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False) for chat in batch]
        encoded = tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False,
                            return_attention_mask=True)
        width = encoded["input_ids"].shape[1]
        lengths = encoded["attention_mask"].sum(dim=1).tolist()
        if width > 8192 or min(lengths) == 0:
            raise ValueError("Unexpected input length")
        with torch.inference_mode():
            out = model.generate(**encoded.to("cuda:0"), do_sample=False, max_new_tokens=LIMIT,
                                 pad_token_id=tokenizer.pad_token_id, eos_token_id=eos,
                                 return_dict_in_generate=False)
        replies = [split_reply(tokenizer, ids, stops, n)
                   for ids, n in zip(out[:, width:].tolist(), lengths, strict=True)]
        elapsed = round((perf_counter() - start) / len(batch), 6)
        emit(stream, [dict(r, seconds=elapsed) for r in replies])
        del out, encoded


if __name__ == "__main__":
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        main(output)
