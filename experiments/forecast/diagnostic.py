"""Post-freeze checks on the fixed menus. No draws, fits or inference."""
import argparse
from fractions import Fraction
import json
from pathlib import Path

from .policy import ARMS, HERE
from .report import tables, require


def distribution(options):
    """Exact count distribution under independent uniform choices on given menus."""
    mass = [Fraction(1)]
    for hits, size in options:
        require(size > 0 and 0 <= hits <= size, "Invalid menu")
        if not hits:
            continue
        p = Fraction(hits, size)
        mass = [a*(1-p)+b*p for a,b in zip([*mass, 0], [0, *mass], strict=True)]
    require(sum(mass) == 1, "Lost probability mass")
    return mass


def consistency(forecasts):
    """Secondary label-only intervention. No new decisions or unobserved scores."""
    rows = [r for r in forecasts if r["forecast_stage"]]
    positive = [r for r in rows if r["expected"] == "通过"]
    keep = [r for r in positive if r["predicted_cleared"]]
    result = {"conflicts":len(positive)-len(keep)}
    for tag, selected in (("raw", positive), ("consistent", keep), ("reject_all", [])):
        result[tag] = dict(correct=sum((r in selected) == bool(r["would_pass"]) for r in rows),
                           pass_hits=sum(r["would_pass"] for r in selected))
    return result


def diagnostic(data):
    paired, attempts, forecasts = tables(data)
    print("Post-freeze label-only comparison", consistency(forecasts))
    print("Exact secondary diagnostic. Menus held fixed, not a full reroll of the paths.")
    for arm in ARMS:
        slots = [r for r in attempts if r["arm"] == arm and r["slot"] == "explorer"]
        pairs = [(r["passable"], r["n_options"]) for r in slots]
        m = distribution(pairs)
        actual = sum(r["rescued"] for r in slots)
        print(arm, "nonzero opportunities", [p for p in pairs if p[0]],
              "mass from zero", [str(p) for p in m], "E", float(sum(i*v for i,v in enumerate(m))),
              "actual", actual, "P(X>=actual)", float(sum(m[actual:])))
    source = json.loads((HERE.parent/"retest/evidence/trial.json").read_text(encoding="utf8"))
    old = {d["seed"]:d for d in source["seeds"]}
    prompts, actions = [], []
    for d in data["seeds"]:
        prior = old[d["seed"]]
        for k, j in zip(d["arms"]["D"]["calls"], prior["arms"]["V1"]["calls"], strict=True):
            a, b = d["calls"][k], prior["calls"][j]
            prompts.append(a["attempts"][0]["prompt_sha"] == b["attempts"][0]["prompt_sha"])
            actions.append(a["action"] == b["action"])
    print("Direct control and original V1, first prompts equal", sum(prompts), "/", len(prompts),
          "actions equal", sum(actions), "/", len(actions))
    print("Explorers changed relative to D",
          [sum(r["P_"+k] != r["D_"+k] for r in paired) for k in ("t01_explorer", "t02_explorer")])
    for key in ("D", "R"):
        cases = [r for r in paired if r["P_final"] != r[key+"_final"]]
        print("P minus", key, "changed finals", [(r["seed"],
              round(r["P_final_mse"]-r[key+"_final_mse"], 4)) for r in cases])
    print("P predicted and acted on valuable retests",
          [(r["seed"], r["model"], r["expected"], r["P_retest"], r["P_promoted"])
           for r in forecasts if r["would_pass"]])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--trial", type=Path, default=HERE/"evidence/trial.json")
    diagnostic(json.loads(cli.parse_args().trial.read_text(encoding="utf8")))
