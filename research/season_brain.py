"""Open proposals. Static instructions include no estimator choices or previous solutions."""
from __future__ import annotations

import ast
import inspect
import re

from .design import api_index

REQUEST = {
    "V": "Predict anonymous held-out group profiles from numerical descriptors. Find a generalizable solution with strong discrimination and low error.",
    "H": "From numerical event observations, rank rare signals and decide what fraction to retain. Improve weighted discovery significance on unseen events.",
}
SIGNATURE = {"V": "def contest(X,Y,Q):", "H": "def contest(X,y,w,Q):"}
CONTRACT = {
    "V": """X=(150,304) standardized group descriptors: log size, log depth, two moments and 300 correlations. Y=(150,18080) nonnegative profile means. Q=(150,304) unseen groups. Return a (len(Q),Y.shape[1]) array of means. Evaluator clips to [0,12] before fixed resampling. Public score on 50 groups averages positive normalized gains versus a constant reference in PDS (L1 discrimination, higher), DES (set overlap, higher), MAE (absolute error, lower). A separate train-only pilot measures error. There are too many outputs for separate fits per column. Do not rely on row order.""",
    "H": """X=(250000,30) float event observations, y=(250000,) binary float labels with signal=1, w positive event weights, Q=(550000,30) unseen events. -999 denotes missing measurements. Return a continuous signal ranking vector shape (len(Q),) with larger meaning more signal. A fraction is selected before evaluation. Public score uses 100000 hidden rows and is sqrt(2*((s+b+10)*log(1+s/(b+10))-s)), with selected weighted signal s and background b. Higher is better. A separate train-only pilot measures performance. Do not rely on row order.""",
}
LIMITS = ("Use read-only numerical inputs and a single CPU with 5 GiB. Pilot timeout 18 s, full timeout 100 s. "
          "Only numpy, scipy and installed machine learning packages, no I/O. No network. "
          "No case identifiers. Sample counts change on the pilot. Avoid accidental use of public scores as parameters.")


def prepare(raw, task):
    """Repair formatting and resolve only class names the model wrote itself."""
    lines = raw.split(chr(96) * 3, 1)[0].strip().expandtabs(4).splitlines()
    if len(lines) < 2 or lines[0].strip() != SIGNATURE[task]:
        raise ValueError("Missing function or wrong argument list")
    body = []
    for line in lines[1:]:
        if not line.strip():
            continue
        if not line[0].isspace() and not line.lstrip().startswith("#"):
            break
        body.append(line)
        if line.lstrip().startswith("return ") and len(line) - len(line.lstrip()) <= 5:
            try:
                ast.parse("\n".join(lines[:1] + body))
                break
            except SyntaxError:
                pass
    if not body:
        raise ValueError("Empty function")
    code = "\n".join(lines[:1] + body)
    try:
        parsed = ast.parse(code)
    except IndentationError:
        cleaned = ["    "+s.lstrip() if len(s)-len(s.lstrip()) <= 5 else s for s in body]
        parsed = ast.parse("\n".join(lines[:1] + cleaned))
    if len(parsed.body) != 1 or not isinstance(parsed.body[0], ast.FunctionDef):
        raise ValueError("Define one contest function")
    nodes = list(ast.walk(parsed))
    if not any(isinstance(n, ast.Return) for n in nodes):
        raise ValueError("Return predictions for Q")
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
    return f"R{row['id']} {row['title']} {result} | pilot {fmt(row.get('pilot', {}))}"


def history(rows):
    best = max((r for r in rows if r["score"] is not None), key=lambda r: r["score"], default=None)
    recent = "\n".join(feedback(r) for r in rows[-7:])
    memory = "\n".join(r["reflection"][:320] for r in rows[-2:] if r.get("reflection"))
    tried = list(dict.fromkeys(methods(r["code"]) for r in rows[-35:] if r["code"]))
    plateau = len(rows) - best["id"] if best else len(rows)
    head = ("Best so far: " + feedback(best) if best else "No valid submission yet.")
    return (head + "\nRecent measured outcomes:\n" + recent + "\nUnverified notes:\n" + memory
            + "\nRecently attempted: " + ", ".join(tried)), best, plateau


class Researcher:
    def __init__(self, task, llm, profile, seed):
        self.task, self.llm, self.seed = task, llm, seed
        self.context = REQUEST[task] + "\n" + CONTRACT[task] + "\n" + profile + "\n" + LIMITS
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
        row["hypothesis"] = self.ask("Meta", prompt + f"\nTrial {r}, {int(left)}s remaining. Give one testable hypothesis, a specific implementation and expected metric direction. Three concise English sentences. No code.",
                                      "My hypothesis is that ", 168, .82 if pivot or independent else .57)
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
            extra = "\nPrevious best, only for reference:\n" + best["code"][:1650]
        return self.program(row, extra)

    def program(self, row, extra):
        task = ("Write compact Python implementing the proposed experiment. np is already bound. "
                "Import needed classes inside the function. Use seed 42 for randomness. "
                "Avoid parallel jobs. Do not use ellipses. Return exactly the numeric predictions. "
                "Complete the given function body in at most 22 lines. No markdown or tests.")
        compact = bool(row["repairs"]) or row["id"] % 3 == 1
        if compact:
            task = ("Write a compact supervised prediction function, starting with model = . "
                    "The installed sklearn estimator class names are automatically resolved. "
                    "Do not write imports. Use one efficient estimator of your own choice. "
                    "A stochastic estimator must use random_state=42. Use at most 8 lines. "
                    + ("Fit on X,Y. Return model.predict(Q) or your transformation of the result."
                       if self.task == "V" else
                       "Fit on X,y. Return continuous scores such as model.predict_proba(Q)[:,1]."))
        prefix = self.sig + "\n    " + ("model = " if compact else "")
        return self.ask("Task", "Design: " + row["hypothesis"] + extra + "\n" + task,
                        prefix, 260 if compact else 465, .38 if row["repairs"] else .29)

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
        return self.ask("Reviewer", f"Hypothesis: {row['hypothesis']}\nExecuted:\n{row['code'][:1000]}\n"
                        f"Prior best: {before}\nObservation: {evidence}\n"
                        "Check the facts. Did this experiment actually support the hypothesis? If execution failed, it did not test it. State the evidence and one possible next test. Two English sentences.",
                        "The evidence ", 147, .3)
