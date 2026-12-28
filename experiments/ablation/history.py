"""Reconstruct old decision menus without training, inference or holdout scores.

Only remove the last anchor override. The replay keeps the observed trajectory up
to the F menu and never predicts what the agent would select in a different menu.
"""
import argparse
import csv
from collections import Counter
from io import StringIO
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "verified" / "evidence"
ARMS = ("original", "cell", "enhanced", "rule")
ANCHOR = "loading+overlap"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def kind(menu, parent):
    if not menu:
        return "instruction"
    if len(menu) > 1:
        return "free"
    return "rollback" if menu[0] == parent else "single"


def row(mode, seed, arm, stage, parent, proposed, checked, actual, selected, replay):
    require((selected in actual) if actual else not selected, "choice outside menu")
    return dict(round=mode, seed=seed, arm=arm, stage=stage, parent=parent,
                n_proposed=len(proposed), proposed="|".join(proposed),
                n_checked=len(checked), checked="|".join(checked),
                n_actual=len(actual), actual="|".join(actual),
                status=kind(actual, parent), selected=selected,
                n_parent_only=len(replay), parent_only="|".join(replay),
                parent_status=kind(replay, parent),
                added="|".join(k for k in replay if k not in actual),
                removed="|".join(k for k in actual if k not in replay),
                newly_free=int(len(replay) > 1 and len(actual) == 1))


def menus(record, mode, seed, arm):
    f, checks = record["frozen"], record["checks"]
    history = f["history"]
    require((f["seed"], f["arm"]) == (seed, arm) and len(history) == 3, "wrong run")
    if arm == "original":
        # The original M01 gives an instruction and makes no model selection.
        require(not checks and len(set(history)) == 3, "unexpected original history")
        yield row(mode, seed, arm, "M01", history[1], [], [], [], "", [])
        yield row(mode, seed, arm, "F", history[1], history, history, history, f["choice"], history)
        return

    require(len(f["evidence"]) == 2 and f["choice"] == history[2], "missing decision")
    for i, stage in enumerate(("M01", "F")):
        report = f["evidence"][i]
        parent, proposals = report["parent"], report["proposals"]
        actual, selected = list(report["eligible"]), report["selected"]
        require(parent == history[i] and selected == history[i+1], "broken trajectory")
        label = ("T01", "T02")[i]
        events = [c for c in checks if c["stage"] in (label, label+"_merge")]
        require(len(proposals) == len(set(proposals)) == 2 and
                [c["candidate"] for c in events if c["stage"] == label] == proposals,
                "missing or mismatched proposal checks")
        require(all(c["parent"] == parent for c in events), "wrong parent")
        # Match the independently logged full checks to the agent-visible report.
        audited = events[:]
        use_anchor = i == 1 and arm in ("rule", "enhanced")
        if use_anchor:
            anchors = [c for c in checks if c["stage"] == "anchor_check"]
            require(len(anchors) == 1 and anchors[0]["candidate"] == ANCHOR and
                    anchors[0]["parent"] == "base", "missing anchor check")
            challenges = [c for c in checks if c["stage"] == "challenge"]
            audited += anchors + challenges
        require([(c["candidate"], c["parent"], c["failures"]) for c in audited] ==
                [(c["candidate"], c["compared_with"], c["rejected_for"]) for c in report["checks"]],
                "missing or inconsistent check history")
        require(all(c["failures"] or c["refit"]["pass"] is True for c in audited),
                "unchecked promotion")
        accepted = [c["candidate"] for c in events if not c["failures"]]
        replay = accepted or [parent]
        expected = replay
        if use_anchor and not anchors[0]["failures"]:
            opponents = [k for k in [parent, *accepted] if k not in ("base", ANCHOR)]
            require([c["candidate"] for c in challenges] == opponents and
                    all(c["parent"] == ANCHOR for c in challenges), "incomplete challenges")
            expected = [c["candidate"] for c in challenges if not c["failures"]] or [ANCHOR]
        require(expected == actual, "cannot reproduce actual menu")
        yield row(mode, seed, arm, stage, parent, proposals, [c["candidate"] for c in events],
                  actual, selected, replay)


def rows():
    for mode in ("raw", "bounded"):
        for arm in ARMS:
            for seed in range(10, 15):
                path = EVIDENCE / mode / f"{arm}-{seed}.json"
                try:
                    yield from menus(json.loads(path.read_text(encoding="utf-8")), mode, seed, arm)
                except (KeyError, ValueError, OSError) as exc:
                    raise ValueError(f"Incomplete evidence in {path.name} ({mode}): {exc}") from exc


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "history.csv")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    data = list(rows())
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    if args.check:
        if args.out.read_text(encoding="utf-8") != stream.getvalue():
            cli.error("history CSV differs from archived evidence")
    else:
        args.out.write_bytes(stream.getvalue().encode("utf-8"))
    print("round arm stage observed parent_only newly_free")
    for key in dict.fromkeys((r["round"], r["arm"], r["stage"]) for r in data):
        subset = [r for r in data if (r["round"], r["arm"], r["stage"]) == key]
        print(*key, *(dict(Counter(r[k] for r in subset)) for k in ("status", "parent_status")),
              sum(r["newly_free"] for r in subset))


if __name__ == "__main__":
    main()
