"""Compare explicit implementation claims with recorded calls, never with scores.

A match means only that a specified call/setting was observed. It does not
establish that the operation affected the predictions or improved the metric.
"""
from __future__ import annotations

import ast
import math
import re

_FIT = {"fit", "partial_fit", "fit_predict", "fit_transform"}
_ESTIMATOR = re.compile(
    r"\b(?:[A-Z]\w*(?:Classifier|Regressor|Regression|Scaler|Ridge|SVC|SVR)"
    r"|Ridge|Lasso|ElasticNet|SVC|SVR|PCA|StandardScaler|XGBoost)\b"
)
_VALUE = re.compile(
    r"\b(n_estimators|max_depth|learning_rate|alpha|gamma|max_iter|fit_intercept|"
    r"min_samples_leaf|n_neighbors|n_components)\s*=\s*"
    r"(True|False|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"(?![\w.+*/-])"
)


def _proposal(text):
    # Focus on the proposed action. Ignore history, alternatives and examples.
    clean = re.sub(r"[*\x60]", "", text)
    clean = re.split(r"\b(?:expected (?:metric|result|outcome)|evaluation criteria)\b",
                     clean, maxsplit=1, flags=re.I)[0]
    clean = re.split(r"\b(?:implementation|proposed method)\s*:", clean, flags=re.I)[-1]
    clean = re.sub(r"\((?:e\.g\.|for example|such as)[^)]*\)", "", clean, flags=re.I)
    skip = re.compile(r"\b(?:no|not|without|avoid|instead of|rather than|previous\w*|failed|"
                      r"baseline|or|might|maybe|possibly|if|could|remove|disable|unlike|"
                      r"such as|for example|versus|compared to)\b|e\.g\.", re.I)
    return " ".join(s for s in re.split(r"[\n;]|(?<=[.!?])\s+", clean)
                    if not skip.search(s) and not re.search(r"sample_weight\s*=\s*None\b", s))


def _simple_fit(code):
    """Only infer absence for a direct fit, not a hand-written training loop."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return False
    nodes = list(ast.walk(tree))
    if any(isinstance(x, (ast.Lambda, ast.For, ast.While, ast.ClassDef)) for x in nodes):
        return False
    functions = [x for x in nodes if isinstance(x, ast.FunctionDef)]
    return len(functions) <= 1 and any(
        isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute)
        and x.func.attr == "fit" and len(x.args) >= 2
        and isinstance(x.args[1], ast.Name) and x.args[1].id in {"Y", "y"}
        for x in nodes)


def _same(actual, expected):
    if type(expected) is bool:
        return actual is expected
    return type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=1e-7)


def audit(hypothesis: str, code: str, events: list[dict]) -> dict:
    """Check concrete claims only. An empty or incomplete trace cannot confirm one."""
    intent = re.sub(r"\bXGBoost(Classifier|Regressor)\b", r"XGB\1", _proposal(hypothesis))
    fits = [e for e in events if e.get("method") in _FIT and e.get("name")]
    trained = [e for e in fits if e["method"] != "fit_transform"
               and not e["name"].endswith(("Scaler", "Transformer"))
               and e["name"] not in {"Pipeline", "PCA"}]
    observed = {e["name"] for e in fits}
    params = [e.get("params", {}) for e in trained]
    # Never use a constructor, dead code or a mention in the model's review as proof.
    checks = {}

    def check(label, match, complete):
        checks[label] = "seen" if match else ("missing" if complete else "unknown")

    for name in dict.fromkeys(_ESTIMATOR.findall(intent)):
        present = (any(n.startswith("XGB") for n in observed) if name == "XGBoost"
                   else name in observed)
        preprocessing = name.endswith("Scaler") or name == "PCA"
        check(name, present, bool(trained) and not preprocessing)

    if re.search(r"\bcustom(?:ized)?[- ]+(?:loss|objective)\b", intent, re.I):
        callable_loss = any(p.get(k) == "<callable>" for p in params
                            for k in ("loss", "objective", "obj"))
        check("custom loss", callable_loss, bool(trained) and _simple_fit(code))

    if re.search(r"\bsample_weight\b|\b(?:use|apply|pass|using|with)\s+(?:the\s+)?"
                 r"(?:sample weights?|sample weighting)\b|\b(?:fit|train)\b.{0,35}"
                 r"\bwith (?:the )?event weights\b", intent, re.I):
        check("sample_weight", any(e.get("sample_weight") is True for e in trained),
              bool(trained) and all("sample_weight" in e for e in trained))

    values = {}
    for key, literal in _VALUE.findall(intent):
        values.setdefault(key, set()).add(literal)
    for key, literals in values.items():
        if len(literals) != 1:
            check(key, False, False)
            continue
        value = next(iter(literals))
        target = {"True": True, "False": False}.get(value)
        if target is None:
            target = float(value)
        candidates = [e["params"][key] for e in fits if key in e.get("params", {})]
        check(key + "=" + value, any(_same(x, target) for x in candidates), bool(candidates))

    issues = [k for k, v in checks.items() if v == "missing"]
    if issues:
        status = "mismatch"
        summary = "Missing from observed fits: " + ", ".join(issues)
    elif not checks or "unknown" in checks.values():
        status = "unverified"
        summary = "Insufficient call evidence for this proposal."
    else:
        status = "supported"
        summary = "Observed in fitted calls: " + ", ".join(checks)
    return dict(status=status, summary=summary[:240], claims=list(checks))
