"""Recover unambiguous Python formatting from the model without executing it.

Never infer a missing estimator, fill a parameter or splice competing programs.
The caller still validates the resource contract and runs the isolated pilot.
"""
from __future__ import annotations

import ast
import re


_ARGS = {"V": "X,Y,Q", "H": "X,y,w,Q"}
_HEADER = re.compile(r"^[ \t]*def\s+contest\s*\(([^()\n]*)\)\s*:(.*)$")
_FENCE = re.compile(r"^\s*(?:```|~~~)(?:python3?|py)?\s*$", re.I)
_HOLE = re.compile(r"model\s*=\s*(?:\.\.\.)?\s*(?:#.*)?$")
_NOTE = re.compile(r"(?:Explanation|Notes?|Here is|This (?:function|model|code)|The (?:function|model|code))\b", re.I)
_MISSING = "Empty model assignment. Write executable Python with a real constructor call. No templates or comments."


def _content(lines):
    return [s.strip() for s in lines if s.strip() and not s.lstrip().startswith("#")]


def _stub(lines):
    """Recognize a blank generation prefix or an unfinished answer template."""
    items = _content(lines)
    if not items or items in (["..."], ["pass"], ["from"], ["return ..."]):
        return True
    if not _HOLE.fullmatch(items[0]):
        return False
    return all(re.fullmatch(r"model\.fit\(X,\s*[Yy](?:,\s*w)?\)|"
                            r"return model\.predict(?:_proba)?\(Q\)(?:\[:,\s*1\])?", s)
               for s in items[1:])


def _body(lines):
    # A frequent completion contains a blank template and *then* a standalone
    # implementation. Only discard that exact stub, not arbitrary earlier code.
    for i, line in enumerate(lines):
        if re.match(r"^model\s*=\s*\w", line) and _stub(lines[:i]):
            return lines[i:]
    return lines


def _parse(header, body):
    if any(_HOLE.fullmatch(s.strip()) for s in body):
        raise ValueError(_MISSING)
    if any(re.match(r"^\s*model\s*=\s*\d+[A-Za-z_]", s) and
           not re.match(r"^\s*model\s*=\s*\d+[eE][-+]?\d", s) for s in body):
        raise ValueError("A method description is not a Python expression. Use an importable class and call its constructor.")
    try:
        tree = ast.parse(header + "\n" + "\n".join(body))
    except IndentationError:
        # Uneven indentation in flat completions is recoverable. Never flatten
        # a nested suite since it would change the control flow.
        if any(re.match(r"\s*(?:async|if|elif|else|for|while|def|class|try|except|finally|with|match|case)\b", s)
               or "'''" in s or '"""' in s for s in body):
            raise
        tree = ast.parse(header + "\n" + "\n".join("    " + s.lstrip() for s in body))
    if len(tree.body) != 1:
        raise ValueError("Unexpected code after contest. Return one function.")
    fn = tree.body[0]
    if any(isinstance(n, ast.Return) for n in fn.body[:-1]):
        raise ValueError("Multiple implementations after a return. Give one complete function.")
    if not any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn)):
        raise ValueError("Return predictions for Q")
    if any(isinstance(n, (ast.Expr, ast.Assign, ast.Return))
           and isinstance(n.value, ast.Constant) and n.value.value is Ellipsis for n in ast.walk(fn)):
        raise ValueError("Replace the ellipsis with executable Python.")
    return header + "\n" + ast.unparse(fn).split("\n", 1)[1]


def normalize(raw: str, task: str) -> str:
    """Extract one complete contest function, tolerating repeated identical copies."""
    header = f"def contest({_ARGS[task]}):"
    blocks, current = [], None
    for s in raw.expandtabs(4).splitlines():
        match = _HEADER.fullmatch(s)
        if match:
            if ",".join(x.strip() for x in match[1].split(",")) != _ARGS[task]:
                raise ValueError("Wrong argument list. Use " + header)
            current = []
            blocks.append(current)
            if match[2].strip() and not match[2].lstrip().startswith("#"):
                current.append("    " + match[2].lstrip())
        elif _FENCE.fullmatch(s):
            current = None
        elif current is not None:
            current.append(s)
        elif s.strip() and not s.lstrip().startswith("#"):
            # Preamble or commentary may surround a fence. Do not lose
            # executable statements that might supply imports or parameters.
            try:
                module = ast.parse(s.strip())
            except SyntaxError:
                continue
            if any(not isinstance(n, ast.Expr) or not isinstance(n.value, (ast.Name, ast.Constant))
                   for n in module.body):
                raise ValueError("Move all code inside the contest function.")
    if not blocks:
        raise ValueError("Missing function. Start with " + header)
    versions = set()
    for block in blocks:
        body = _body(block)
        if len(blocks) > 1 and _stub(body):
            continue
        for i, line in enumerate(body):
            if not line.startswith(" ") and _NOTE.match(line):
                tail = _content(body[i:])
                if len(tail) == 1 and not any(x in line for x in ("=", ";", "(", ")")):
                    body = body[:i]
                    break
        if _content(body):
            versions.add(_parse(header, body))
    if len(versions) != 1:
        if not versions:
            raise ValueError("No complete function. Supply working code that returns predictions.")
        raise ValueError("Conflicting contest functions. Return exactly one implementation.")
    return versions.pop()
