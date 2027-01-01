"""Open proposals. Static instructions include no estimator choices or previous solutions."""
from __future__ import annotations

import ast
import inspect
import re

from .design import api_index
from .season_format import normalize
from .season_objective import instructions

REQUEST = {
    "V": "This is continuous multi-output regression. Predict anonymous held-out group profiles from numerical descriptors. Find a generalizable solution with strong discrimination and low error.",
    "H": "From numerical event observations, rank rare signals and decide what fraction to retain. Improve weighted discovery significance on unseen events.",
}
SIGNATURE = {"V": "def contest(X,Y,Q):", "H": "def contest(X,y,w,Q):"}
CONTRACT = {
    "V": """Regression only. Y contains 18,080 continuous regression targets, never class labels. Use a native multi-target regressor or vectorized mathematics. X=(150,304) standardized group descriptors: log size, log depth, two moments and 300 correlations. Y=(150,18080) nonnegative profile means. Q=(150,304) unseen groups. Return a (len(Q),Y.shape[1]) array of means. Evaluator clips to [0,12] before fixed resampling. Public score on 50 groups averages positive normalized gains versus a constant reference in PDS (L1 discrimination, higher), DES (set overlap, higher), MAE (absolute error, lower). A separate train-only pilot measures error. There are too many outputs for separate fits per column. Do not rely on row order.""",
    "H": """This is binary classification with a probability ranking. X=(250000,30) float event observations, y=(250000,) binary float labels with signal=1, w positive event weights, Q=(550000,30) unseen events. -999 denotes missing measurements. Return a continuous signal ranking vector shape (len(Q),) with larger meaning more signal. A fraction is selected before evaluation. Public score uses 100000 hidden rows and is sqrt(2*((s+b+10)*log(1+s/(b+10))-s)), with selected weighted signal s and background b. Higher is better. A separate train-only pilot measures performance. Do not rely on row order.""",
}
LIMITS = ("Use read-only numerical inputs and a single CPU with 5 GiB. Pilot timeout 18 s, full timeout 100 s. "
          "Use numpy, scipy or installed CPU machine learning packages. No external deep learning frameworks, no I/O. No network. "
          "No case identifiers. Sample counts change on the pilot. Avoid accidental use of public scores as parameters.")


def prepare(raw, task):
    """Repair formatting and resolve only class names the model wrote itself."""
    parsed = ast.parse(normalize(raw, task))
    if len(parsed.body) != 1 or not isinstance(parsed.body[0], ast.FunctionDef):
        raise ValueError("Define one contest function")
    nodes = list(ast.walk(parsed))
    if not any(isinstance(n, ast.Return) for n in nodes):
        raise ValueError("Return predictions for Q")
    # One fit per target would train 18,080 separate estimators on each pilot.
    if task == "V" and any(isinstance(n, ast.alias) and n.name in
                           {"MultiOutputRegressor", "RegressorChain"} for n in nodes):
        raise ValueError("Per-column fitting exceeds this budget. Use one native multi-target fit(X,Y).")
    for node in nodes:
        if isinstance(node, ast.keyword) and node.arg in {"n_jobs", "nthread", "n_estimators"}:
            limit = 400 if node.arg == "n_estimators" else 1
            if not isinstance(node.value, ast.Constant) or type(node.value.value) != int or not 1 <= node.value.value <= limit:
                raise ValueError(f"Specify {node.arg} as a literal integer from 1 to {limit} or omit it.")
    names = {n.id for n in nodes if isinstance(n, ast.Name)}
    imported = {n.asname or n.name for n in nodes if isinstance(n, ast.alias)}
    needed = sorted(names - imported)
    classes = api_index()
    for name in needed:
        if name in classes:
            mod = ".".join(classes[name].__module__.split(".")[:2])
        elif name in ("XGBClassifier", "XGBRegressor"):
            mod = "xgboost"
        elif name in ("make_pipeline", "Pipeline"):
            mod = "sklearn.pipeline"
        else:
            continue
        parsed.body[0].body.insert(0, ast.parse("from " + mod + " import " + name).body[0])
    return ast.unparse(parsed) + "\n"


def methods(code):
    names = list(dict.fromkeys(re.findall(r"\b([A-Z][A-Za-z0-9_]{2,})\s*\(", code)))
    return " + ".join(names)[:100] or "NumPy"


def title(code):
    opts = re.findall(r"\b([a-z_]+=(?:[0-9.]+|True|False))", code)
    return (methods(code) + " " + ", ".join(opts))[:145].strip()


def fmt(d):
    return ", ".join(f"{k}={v:.6g}" for k, v in d.items() if isinstance(v, (int, float)))


def feedback(row):
    result = (f"public={row['score']:.7g} " + fmt(row["metrics"]) if row["score"] is not None
              else "no submission: " + row.get("error", "")[:145])
    if row.get("observed_score") is not None:
        result = f"measured {row['observed_score']:.6g}, {row['error']}"
    observation = row.get("verification", {}).get("summary", "")
    return f"R{row['id']} {row['title']} {result} | pilot {fmt(row.get('pilot', {}))} | {observation}"


def history(rows):
    best = max((r for r in rows if r["score"] is not None), key=lambda r: r["score"], default=None)
    recent = "\n".join(feedback(r) for r in rows[-7:])
    memory = "\n".join(r["reflection"][:320] for r in rows[-2:] if r.get("reflection") and r.get("reflection_ok"))
    tried = list(dict.fromkeys(methods(r["code"]) for r in rows[-35:] if r["code"]))
    plateau = len(rows) - best["id"] if best else len(rows)
    head = ("Best so far: " + feedback(best) if best else "No valid submission yet.")
    return (head + "\nRecent measured outcomes:\n" + recent + "\nUnverified notes:\n" + memory
            + "\nRecently attempted: " + ", ".join(tried)), best, plateau


class Researcher:
    def __init__(self, task, llm, profile, seed, goal=None, calibrate=False):
        self.task, self.llm, self.seed = task, llm, seed
        self.context = REQUEST[task] + "\n" + CONTRACT[task] + "\n" + profile + "\n" + LIMITS
        self.goal = goal or {}
        self.context += instructions(self.goal)
        if calibrate:
            self.context += (" Your proposed fraction will be compared with training-only AMS. "
                             "The host sets the final cutoff on the training pilot before scoring.")
        self.sig = SIGNATURE[task]
        self.i = 0

    def ask(self, role, msg, prefix, length, heat):
        self.i += 1
        context = self.context
        if role == "Task":
            contract = ("Multi-output regression. X (n,304) features and Y (n,18080) target means. Q (m,304) new features. Return estimates of Y for Q shape (m,18080). Fit all outputs at once."
                        if self.task == "V" else
                        "Binary classification. X (n,30) features, y (n,) binary 0/1, w (n,) optional training weights. Missing value is -999. Q (m,30) new features. Return continuous scores for class 1 on Q shape (m,).")
            context = contract + " Arrays are pre-split. Fit on X. Predict on Q only. Never calculate metrics, thresholds, validation splits or cross-validation in this function. Do not hardcode n or m.\n" + LIMITS
        return self.llm.generate(role, context + "\n" + msg, prefix=prefix, limit=length,
                                 seed=self.seed * 100000 + self.i, temperature=heat)

    def plan(self):
        return self.ask("Planner", "Design a research program with a testable hypothesis, expected result and a condition that would refute it. English, be brief.",
                        "I will investigate ", 225, .58)

    def propose(self, row, rows, plan, left):
        trail, best, plateau = history(rows)
        r = row["id"]
        independent = r % 6 == 0
        pivot = plateau >= 3 or r % 4 == 0
        prompt = ("Form an independent hypothesis from the data summary. Do not assume any one approach."
                  if independent else trail + "\n" + (
                  "Propose a genuinely different approach. Explain why the previous line failed. Avoid repeating any recent family."
                  if pivot else "Decide whether to refine or change direction. Justify with the observed evidence."))
        if r == 1:
            prompt = plan
        row["feedback"] = feedback(rows[-1]) if rows else "First experiment, no public evidence yet."
        row["mode"] = "independent" if independent else ("reconsider" if pivot else "review")
        kind = "native multi-output REGRESSION" if self.task == "V" else "binary classification and ranking"
        row["hypothesis"] = self.ask("Meta", prompt + f"\nTrial {r}, {int(left)}s remaining. Task: {kind}. "
                                      "Name one fast, concrete Python class with new hyperparameters. "
                                      "Explain why it should improve the target metric. No code or markup. Two short sentences.",
                                      f"For {kind} I propose ", 104, .82 if pivot or independent else .57)
        if self.task == "H":
            request = ("" if independent else trail) + "\n" + row["hypothesis"]
            result = self.ask("Meta", request + "\nDecide the fraction of Q to retain as signal in [0.01,0.50]. Return one decimal only.",
                              "0.", 6, .64)
            m = re.match(r"0\.\d+", result)
            if not m or not .01 <= float(m[0]) <= .50:
                raise ValueError("Proposed selection fraction outside [0.01,0.50]")
            row["fraction"] = round(float(m[0]), 5)
        extra = ""
        if best and not pivot and not independent:
            extra = "\nPrevious best, only for reference; do not repeat it:\n" + best["code"][:1350]
        if not independent:
            extra += "\nRecent implementations to distinguish your code from: " + " | ".join(r["title"][:100] for r in rows[-5:])
        return self.program(row, extra)

    def program(self, row, extra):
        target = ("Y contains continuous values. Classifiers cannot fit continuous Y. Fit a regressor on X,Y for ALL columns simultaneously. Predict Q with the same transforms as X. "
                  "Use a single vectorized fit(X,Y), never a wrapper looping over 18080 separate models. Distinguish groups without extreme values."
                  if self.task == "V" else "Fit on X,y. Return a vector of continuous scores for Q, "
                  "e.g. the positive class column of predict_proba(Q). The pilot requires at least 20 distinct scores. Never return hard labels.")
        task = ("Write just one executable Python function for this design. Import actual classes inside it. "
                "np is bound. Seed randomness with random_state=42 when supported. "
                "Use valid keyword arguments only. No comments, prose, markdown, templates, external I/O, "
                "parallel jobs or example calls. Include the fit and return statements in 4 to 12 lines. "
                "Use a new parameter setting when an earlier program was duplicated. " + target)
        if row["repairs"]:
            task += (" Repair the reported error with a minimal working implementation, using only essential "
                     "parameters and an appropriate supervised fit. Keep this revision under 7 lines.")
        if row["id"] % 3 == 1 or row["repairs"]:
            task += (" Prefer a direct 4-line solution here: import, instantiate with new settings, "
                     "one supervised fit, return predictions. Do not wrap an estimator in a loop or pipeline.")
        hints = []
        for name in dict.fromkeys(re.findall(r"\b[A-Z][A-Za-z0-9_]{2,}\b", row["hypothesis"])):
            cls = api_index().get(name)
            if cls is not None:
                hints.append(name + " accepts " + ", ".join(inspect.signature(cls).parameters))
        msg = "Design: " + row["hypothesis"] + extra + "\n" + "\n".join(hints[:2]) + "\n" + task
        prefix = self.sig + "\n    "
        if row["repairs"] or row["id"] % 3 != 0:
            prefix += "from "
        return self.ask("Task", msg, prefix, 370, .52 if row["repairs"] else .35)

    def repair(self, row):
        code = row["code"]
        names = api_index()
        notes = []
        for name in dict.fromkeys(re.findall(r"\b[A-Z][A-Za-z0-9_]{3,}\b", code)):
            if name in names:
                notes.append(name + " accepts " + ", ".join(inspect.signature(names[name]).parameters))
        extra = ("\nFailed program:\n" + code[:2200] + "\nProblem: " + row["error"] +
                 "\n" + "\n".join(notes[:2]) + "\nRevise it. Change the effective approach if repeated or too slow.")
        return self.program(row, extra)

    def reflect(self, row, previous):
        evidence = feedback(row)
        before = feedback(previous) if previous else "None"
        note = self.ask("Reviewer", f"Hypothesis: {row['hypothesis']}\nExecuted:\n{row['code'][:1000]}\n"
                        f"Prior best: {before}\nObservation: {evidence}\n"
                        "Only discuss the measured result. Do not attribute gains to a mechanism. "
                        "If execution failed, the hypothesis was not tested. Suggest one change. Two short sentences.",
                        "The evidence ", 108, .3)
        from .season_claims import audit
        verdict = audit(note, row["code"], row.get("events", []))
        # A model's narrative is not itself evidence of an implementation.
        row["reflection_check"] = verdict
        row["reflection_ok"] = bool(row["score"] is not None and verdict["status"] == "supported"
                                    and row["verification"]["status"] == "supported")
        return note
