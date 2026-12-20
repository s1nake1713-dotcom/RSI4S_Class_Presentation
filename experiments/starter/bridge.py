"""Run one verified Starter Kit entry turn, exposing only the host's chosen tool."""
import builtins
import hashlib
import json
import pathlib
import re
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace

from .audit import sources


def _load(payload, filename, **imports):
    """Load only bytes checked by sources(). Never modify sys.path or sys.modules."""
    def local_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in imports:
            raise ImportError(f"Unexpected Starter Kit import: {name}")
        return imports[name]

    module = ModuleType(filename.stem)
    module.__file__ = str(filename)
    module.__builtins__ = dict(vars(builtins), __import__=local_import)
    exec(compile(payload, module.__file__, "exec", dont_inherit=True), module.__dict__)
    return module


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _strict_action(text, name):
    # The upstream parser also accepts free text and repairs some malformed calls.
    # Require one intact JSON call before handing the original text to the entry.
    if not isinstance(text, str):
        raise ValueError("Expected a text response")
    raw = text.strip()
    if raw.startswith("<json>") and raw.endswith("</json>"):
        raw = raw[len("<json>"):-len("</json>")]
    action = json.loads(raw, object_pairs_hook=_unique)
    json.dumps(action, allow_nan=False)
    if (not isinstance(action, dict) or set(action) != {"tool_name", "tool_input"}
            or action["tool_name"] != name or not isinstance(action["tool_input"], dict)
            or "op" in action["tool_input"]):
        raise ValueError(f"Expected exactly one {name} tool call")
    return action


def call(kit, role, run_id, prompt, inputs, tool, generate) -> dict:
    """Send the entry's messages once and return its validated, unexecuted request."""
    stages = {"task": ("T00", "T01", "T02"), "meta": ("M00", "M01", "F")}
    if run_id not in stages.get(role, ()):
        raise ValueError("Invalid role or stage")
    name = tool["name"]
    if not isinstance(name, str) or not name or name in {"finish", "llm"}:
        raise ValueError("Expected a named tool")
    if prompt.count("{inputs}") != 1 or not isinstance(inputs, dict):
        raise ValueError("Expected a prompt with one {inputs} slot and an input object")

    files = sources(kit)
    with TemporaryDirectory() as folder:
        root = pathlib.Path(folder)
        protocol = _load(files["agent/shared/protocol.py"], root / "protocol.py",
                         json=json, hashlib=hashlib, re=re)
        tools = SimpleNamespace(
            describe=lambda context: [tool],
            dispatch=lambda action, context: protocol.dispatch(action, [tool]),
        )
        entry = _load(files[f"agent/{role}/entry.py"], root / "entry.py",
                      json=json, pathlib=pathlib, tools=tools, protocol=protocol)
        # Match the entry's default read_text() encoding. Both roles include task
        # and omit session_info from their model-facing input projection.
        (root / "prompt.txt").write_text(prompt)
        context = {"task": inputs, "session_info": {"run_id": run_id}}
        initial = entry.step({}, context, None)
        request = initial["request"]
        if request["op"] != "llm":
            raise ValueError("Entry did not request a model turn")
        text = generate(request["messages"])
        action = _strict_action(text, name)
        result = entry.step(initial["state"], context, {"text": text})
        dispatched = result["request"]
        if (result["state"].get("last_action") != action
                or dispatched != {"op": name, **action["tool_input"]}):
            raise ValueError("Entry rejected or modified the tool call")
        return dispatched
