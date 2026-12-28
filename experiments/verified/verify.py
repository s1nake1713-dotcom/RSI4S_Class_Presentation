"""Training-only verifier, with deterministic promotion eligibility and logged evidence."""
from concurrent.futures import ThreadPoolExecutor
from statistics import fmean, stdev
import time

import demo
from .training import ANCHOR, OPTIONS, key, policy, read, repeats, save
from . import refit


def evidence(old, new):
    if len(old) != len(new) or len(old) not in (5, 7):
        raise ValueError("Expected five paired repeats, or seven after review")
    if any((a["split"], a["repeat"]) != (b["split"], b["repeat"]) for a, b in zip(old, new)):
        raise ValueError("Unpaired comparison")
    gains = [a["mse"] - b["mse"] for a, b in zip(old, new)]
    mae_drop = fmean(b["mae"] - a["mae"] for a, b in zip(old, new))
    groups = {}
    for k, stats in old[0]["groups"].items():
        a = [x["groups"][k]["mse"] for x in old]
        b = [x["groups"][k]["mse"] for x in new]
        worse = sum(y > x for x, y in zip(a, b))
        drift = (fmean(b) - fmean(a)) / max(fmean(a), 1e-12)
        groups[k] = dict(n=stats["n"], drift=drift, worse=worse,
                         flag=drift > .10 and worse >= len(a)-1)
    return dict(repeats=len(gains), gains=gains, mean=fmean(gains), sd=stdev(gains),
                wins=sum(g > 0 for g in gains), mae100_increase=mae_drop, groups=groups)


def options(parent):
    current = set(policy(parent))
    available = [k for k in OPTIONS if k not in current]
    if len(current) < 2:
        edits = [key([*current, k]) for k in available]
    else:
        edits = [key([keep, k]) for keep in policy(parent) for k in available]
    return dict(zip("ABCD", edits))


def combo(parent, a, b):
    # Two compatible additions, or two independent substitutions.
    p, x, y = map(lambda n: set(policy(n)), [parent, a, b])
    if (x-p) & (y-p) or (p-x) & (p-y):
        return None
    union = (x & y & p) | (x-p) | (y-p)
    if len(union) > 2 or union in (p, x, y):
        return None
    return key(list(union))


class Verifier:
    def __init__(self, root, seed, enhanced):
        self.root, self.seed, self.enhanced = root, seed, enhanced
        self.reads, self.refits, self.events = set(), {}, []
        self.train, _, self.split = demo.split(demo.d0(), seed)
        self.bounded = read(root/"train"/"inputs.json").get("bounded", False)
        self.pool = ThreadPoolExecutor(max_workers=3)

    def rows(self, name, n=1):
        result = []
        for s in repeats(self.seed)[:n]:
            file = self.root / "train" / f"seed-{self.seed}" / f"{name}.{s}.json"
            for _ in range(1200):
                if file.exists():
                    break
                time.sleep(1)
            row = read(file)
            if (row["split"], row["seed"], row["repeat"], row["key"]) != (self.split, self.seed, s, name):
                raise ValueError("Mismatched training cache")
            self.reads.add((name,s))
            result.append(row)
        return result

    def mse(self, name):
        return fmean(r["mse"] for r in self.rows(name, 5))

    def inspect(self, parent, new, label, strong=False):
        d = evidence(self.rows(parent,5), self.rows(new,5))
        event = dict(stage=label, parent=parent, candidate=new, initial=d)
        if self.enhanced and (any(g["flag"] for g in d["groups"].values()) or abs(d["mean"]) <= d["sd"]):
            d = evidence(self.rows(parent,7), self.rows(new,7))
            event["review"] = d
        failures = []
        if d["mean"] <= .5 * d["sd"]:
            failures.append("gain")
        if d["mae100_increase"] > 1.5:
            failures.append("mae")
        if self.enhanced:
            failures.extend("region_" + k for k,g in d["groups"].items() if g["flag"])
        event.update(failures=failures, against_anchor=strong)
        if not failures and new not in self.refits:
            extra = (True,) if getattr(self, "bounded", False) else ()
            self.refits[new] = self.pool.submit(refit.check, self.train, policy(new), *extra)
        self.events.append(event)
        return event

    def passed(self, e):
        if not e["failures"]:
            check = self.refits[e["candidate"]].result()
            e["refit"] = check
            if not check["pass"]:
                e["failures"].append("refit")
        return not e["failures"]

    def brief(self, event):
        ev = event.get("review",event["initial"])
        desc = dict(candidate=event["candidate"], compared_with=event["parent"],
                    gain=round(ev["mean"],4), threshold=round(.5*ev["sd"],4),
                    repeats=ev["repeats"], rejected_for=event["failures"])
        if self.enhanced:
            desc["group_change_pct"] = {k: round(v["drift"]*100,1) for k,v in ev["groups"].items()}
        return desc

    def evaluate(self, parent, nominated, stage):
        if len(nominated) != 2 or len(set(nominated)) != 2:
            raise ValueError("Need two distinct edits")
        start = len(self.events)
        events = [self.inspect(parent,n,stage) for n in nominated]
        accepted = [e["candidate"] for e in events if self.passed(e)]
        if len(accepted) == 2:
            merged = combo(parent, *accepted)
            if merged and self.passed(self.inspect(parent,merged,stage+"_merge")):
                accepted.append(merged)
        # Only a proposal that passed the paired and post-refit checks can be promoted.
        eligible = accepted or [parent]
        if stage == "T02" and self.enhanced:
            anchor_event = self.inspect("base",ANCHOR,"anchor_check")
            if self.passed(anchor_event):
                opponents = list(dict.fromkeys([parent, *accepted]))
                candidates = [self.inspect(ANCHOR,n,"challenge",True)
                              for n in opponents if n not in (ANCHOR,"base")]
                winners = [e["candidate"] for e in candidates if self.passed(e)]
                eligible = winners or [ANCHOR]
        return dict(parent=parent, proposals=nominated,
                    checks=[self.brief(e) for e in self.events[start:]],
                    eligible={k:round(self.mse(k),6) for k in eligible})

    def finish(self, path):
        self.pool.shutdown()
        save(path/"checks.json", self.events)
        return dict(fold_evaluations=len(self.reads), logical_fits=3*len(self.reads)+len(self.refits),
                    refits=len(self.refits), reviews=sum("review" in e for e in self.events),
                    checks=len(self.events), rejected=sum(bool(e["failures"]) for e in self.events))
