"""First-decision sensitivity audit. Never trains a model or scores a holdout."""
import argparse
import json
from pathlib import Path

import demo
from .bridge import call
from .run import META, OPTIONS, inference, tool, compact


def probe(args):
    api = tool("revise_task", "修改下一轮研究指令",
               instruction="给下一轮的具体实验建议", basis="实测依据与局限")
    rows = []
    with inference(args) as generate:
        for seed in range(3):
            folder = args.runs / f"meta{seed}"
            request = json.loads((folder / "M00.request.json").read_text(encoding="utf8"))
            source = json.loads(request["messages"][1]["content"].splitlines()[-1])["task"]
            values = source["diagnostic"]["values"]
            if list(values) != list(OPTIONS) or len(source["history"]) != 1:
                raise ValueError("Unexpected development input")
            for shift in (0, 1):
                inputs = json.loads(compact(source))
                nums = list(values.values())
                coded = dict(zip(values, nums[-shift:] + nums[:-shift]))
                inputs["diagnostic"]["values"] = coded
                record = dict(seed=seed, right_shift=shift, assigned=coded)
                name = f"seed{seed}-shift{shift}"

                def infer(messages):
                    if shift == 0 and request["messages"] != messages:
                        raise ValueError("Different from the original M00")
                    response = generate(messages)
                    demo.save(args.out / (name + ".json"), dict(messages=messages, response=response))
                    if not response["complete"]:
                        raise ValueError("Incomplete response")
                    record.update({k: response[k] for k in ("input_tokens", "output_tokens", "seconds")})
                    return response["text"]

                record["suggestion"] = call(args.kit, "meta", "M00", META, inputs, api, infer)
                print(compact(record), flush=True)
                rows.append(record)
    demo.save(args.out / "sensitivity.json", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kit", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--infer-python", required=True)
    cli.add_argument("--weights", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    probe(args)
