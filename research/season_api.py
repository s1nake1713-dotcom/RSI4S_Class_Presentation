"""Read-only discovery for the offline runner. Model text is data, never an import path."""
from __future__ import annotations

import ast
from collections import Counter
from functools import lru_cache
import inspect
from pathlib import Path
import random
import re


def words(text):
    return set(re.findall("[a-z0-9]+", re.sub("([a-z])([A-Z])", r"\1 \2", text).lower()))


def failure(error):
    x = error.lower()
    if not x:
        return ""
    for name, hints in (
            ("duplicate", ("duplicate program", "same submitted decisions")),
            ("shape", ("per-column", "multioutput", "multi-output", "shape", "continuous-multi")),
            ("runtime", ("timed out", "resource limit", "memoryerror", "unable to allocate")),
            ("insufficient spread", ("degenerate", "continuous event scores")),
            ("goal", ("exceeds 0.", "not eligible")),
            ("mismatch", ("implementation mismatch",)),
            ("unavailable", ("importerror", "modulenotfound", "nameerror")),
            ("parameters", ("parameter", "keyword", "specify n_")),
            ("syntax", ("syntax", "indent", "invalid decimal", "template"))):
        if any(h in x for h in hints):
            return name
    return "other"


@lru_cache(maxsize=2)
def inventory(task):
    """Use installed class tags, constructor signatures and scoring methods."""
    from sklearn.utils import all_estimators
    kind = "regressor" if task == "V" else "classifier"
    entries = {}
    for name, cls in all_estimators(type_filter=kind):
        try:
            model = cls()
            tags = model.__sklearn_tags__()
            if tags.input_tags.positive_only or tags.input_tags.pairwise:
                continue
            if task == "V" and (not tags.target_tags.multi_output or
                                cls.__module__.startswith("sklearn.multioutput")):
                continue
            scoring = "predict" if task == "V" else next(
                (m for m in ("predict_proba", "decision_function") if hasattr(model, m)), None)
            if scoring is None:
                continue
            package = ".".join(cls.__module__.split(".")[:2])
            doc = (inspect.getdoc(cls) or "").split("\n")[0]
            params = tuple(inspect.signature(cls).parameters)
            entries[name] = (package, scoring, params, doc)
        except (AttributeError, TypeError, ValueError):
            continue
    # Inventory the optional, read-only extension from its source tree. No dynamic
    # execution of third-party initialization or model-generated imports here.
    module = Path("xgb/xgboost/sklearn.py")
    if task == "H" and module.is_file():
        tree = ast.parse(module.read_text(encoding="utf8"))
        types = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        for name, node in types.items():
            if not name.endswith("Classifier") or not any(
                    isinstance(f, ast.FunctionDef) and f.name=="predict_proba" for f in node.body):
                continue
            params = []
            for t in (node, types.get("XGBModel")):
                for f in (t.body if t else []):
                    if isinstance(f, ast.FunctionDef) and f.name == "__init__":
                        params.extend(i.arg for i in f.args.kwonlyargs if i.arg != "self")
            entries[name] = ("xgboost", "predict_proba", tuple(dict.fromkeys(params)),
                             (ast.get_docstring(node) or "").split("\n")[0])
    if not entries:
        raise ValueError("no usable local API metadata")
    return entries


def used(row, book):
    events = [e["name"] for e in row.get("events", []) if e["method"] in ("fit", "partial_fit")]
    code = row.get("code", "")
    names = re.findall(r"\b([A-Z]\w+)\s*\(", code)
    return next((n for n in reversed(events or names) if n in book), "")


def trends(rows, book):
    recent = rows[-12:]
    tried = [used(r, book) for r in recent]
    errors = [failure(r["error"]) for r in recent]
    losses = Counter(e for e in errors[-6:] if e)
    repeats = sorted(k for k, v in losses.items() if v >= 2)
    failed = Counter(n for n, e in zip(tried, errors) if n and e)
    for r in recent:
        for attempt in r.get("repairs", []):
            n = used(attempt, book)
            if n and attempt["error"]:
                failed[n] += 1
    avoid = {n for n, count in failed.items() if count >= 2}
    valid = [r for r in rows if r["score"] is not None]
    best = max(valid, key=lambda r:r["score"], default=None)
    stagnant = len(rows) - (best["id"] if best else 0)
    if stagnant >= 5:
        avoid.update(n for n in tried[-3:] if n)
    return dict(repeated=repeats, avoid=sorted(avoid),
                plateau=stagnant, last=tried[-1] if tried else "",
                explore=bool(repeats or avoid or stagnant >= 5))


def lookup(query, book, state, seed, count=6):
    """Match capabilities requested by the model. Diversify ties without using scores."""
    lowered = query.lower().strip()
    if lowered.strip(".! ") in ("skip", "none", "custom"):
        return []
    terms = words(query) - {"class", "classes", "an", "the", "for", "of", "on", "sklearn", "with"}
    # Generic task words should not keep retrieving the same families after a failure.
    terms -= set("multi output target targets regression regressor classifier classification "
                 "matrix numerics a i data search implementation fast api python index weighted "
                 "query local offline available and model fit vectorized".split())
    options = list(book)
    rng = random.Random(seed)
    rng.shuffle(options)
    def relevance(n):
        mod, _, params, doc = book[n]
        return (n not in state["avoid"], n.lower() in lowered,
                3*len(words(n) & terms) + len(words(mod+" "+doc) & terms)
                + len(set(params) & terms))
    ranked = sorted(options, key=relevance, reverse=True)
    eligible = [n for n in ranked if n not in state["avoid"]]
    if not eligible:
        eligible = ranked
    chosen = eligible[:max(1, count//2)]
    other = [n for n in eligible if n not in chosen]
    rng.shuffle(other)
    # Return some different families in addition to the closest capability hits.
    return (chosen+other)[:count]


def describe(book, names):
    return "\n".join(f"{n} | {book[n][0]} | {book[n][1]} | {book[n][3][:75]}" for n in names)


def signature(book, name):
    mod, prediction, params, _ = book[name]
    return (f"from {mod} import {name}\nConstructor keyword names: {', '.join(params[:30])}."
            f" Fit with both training arrays, then call {prediction}(Q).")


def resolve(text, book):
    candidates = re.findall(r"\b[A-Za-z][A-Za-z0-9_]*\b", text)
    by_key = {k.lower():k for k in book}
    for item in candidates:
        if item.lower() in by_key:
            return by_key[item.lower()]
    return ""
