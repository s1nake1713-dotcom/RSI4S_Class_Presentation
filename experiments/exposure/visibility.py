"""Optional check against the private request files after the public trial is frozen.

Only counts are printed. The tool never writes model messages to public outputs.
The structural audit separately checks history fields, layer codes and counts.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from .policy import HERE


def continuous_values(case):
    """Seven non-integer measurements displayed on this archive card."""
    ev = case["checks"][case["model"]]["evidence"]
    return [round(x,6) for x in (-ev["mean"],ev["sd"],ev["mae100_increase"],
            *(100*ev["groups"][k]["drift"] for k in "1234"))]


def verify_private(data, root):
    totals = {m:Counter() for m in "ADHN"}
    for case in data["cases"]:
        old = continuous_values(case)
        if len(old) != 7 or any(x == int(x) for x in old):
            raise ValueError("Revisit the continuous-value check for this panel")
        for mode, counts in totals.items():
            for order in "FR":
                arm = mode+order+"L"
                path = case["arms"][arm]
                basis = path["calls"][2]["action"]["basis"]
                for index in (3,4):
                    for attempt in path["calls"][index]["attempts"]:
                        name = "T01" + ("-format-retry" if attempt["attempt"] else "")
                        filename = root/case["id"]/arm/str(index)/(name+".request.json")
                        raw = filename.read_bytes()
                        if sha256(raw).hexdigest() != attempt["prompt_sha"]:
                            raise ValueError("Unpinned request")
                        prompt = json.dumps(json.loads(raw),ensure_ascii=False)
                        values = {float(x) for x in re.findall(r"(?<![.\d])-?\d+\.\d+(?:[eE][+-]?\d+)?(?![.\d])",prompt)}
                        matches = sum(x in values for x in old)
                        counts["requests"] += 1
                        counts["archive_numbers"] += matches
                        counts["basis_text"] += basis in prompt
                        if matches != (7 if mode=="A" else 0) or basis in prompt:
                            raise ValueError(f"Unexpected historical content at {case['id']}/{arm}/{index}")
    return {m:dict(v) for m,v in totals.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--trial",type=Path,default=HERE/"evidence"/"trial.json")
    args = cli.parse_args()
    print(verify_private(json.loads(args.trial.read_text(encoding="utf8")),args.root))
