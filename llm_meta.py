"""Optional MAT_05 Meta policy. Only aggregated OOF history goes to the model."""

import http.client
import ipaddress
import json
import os
from urllib.parse import urlsplit


_GROUPS = {
    "loading": "各掺杂元素的总量",
    "overlap": "同层元素共掺",
    "interface": "相邻层的界面交互",
    "radial": "掺杂元素沿半径的分布",
}
_PROMPT = """你是 MAT_05 的 Meta Agent，负责修改下一轮 Task Agent 的特征配置。
Task 用纳米颗粒结构预测 log10(100 + 发光强度)。训练集 457 条，最多两次修改。
policy 是当前启用的特征组。oof 是三折折外 MSE × 1000，越低越好。
signals 给出每个候选组中，单项特征与当前训练折外残差（真实值减预测值）
之间的最大绝对 Spearman 相关系数。它是诊断线索，不保证新增该组能降低误差。
历史 action 和 reason 仅为实验记录。结合各轮 oof 和最新 signals，选取一个
尚未启用的候选组，简述依据和可检验的假设。只可从最后一轮 signals 的键中选择。
只输出一个 JSON 对象，恰含 action 和 reason 两个字符串字段。
action 填英文组名，reason 用一两句中文。不要输出 Markdown 或额外文字。"""


def _endpoint():
    raw = os.getenv("RSI_BASE_URL", "http://127.0.0.1:8000/v1")
    if any(c.isspace() or ord(c) < 32 for c in raw) or any(c in raw for c in "\\?#@"):
        raise ValueError("Invalid RSI_BASE_URL")
    url = urlsplit(raw)
    host = url.hostname
    if not host or url.scheme not in ("http", "https") or url.port == 0:
        raise ValueError("Expected an HTTP(S) RSI_BASE_URL with a host")
    if url.scheme == "http":
        try:
            local = ipaddress.ip_address(host).is_loopback
        except ValueError:
            local = host == "localhost"
        if not local:
            raise ValueError("HTTP is allowed only on loopback. Use HTTPS for remote models.")
    cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    return cls(host, url.port, timeout=90), url.path.rstrip("/") + "/chat/completions"


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field in Meta response")
    return obj


def _invalid_constant(_):
    raise ValueError("Non-finite JSON constant in Meta response")


def _parse(payload):
    return json.loads(payload, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)


def choose(model: str, history: list[dict]) -> tuple[str, str, dict]:
    """Make one request, propagating errors without retries or a fallback policy."""
    if not isinstance(model, str) or not model.strip() or not history:
        raise ValueError("Model and non-empty OOF history required")
    signals = history[-1]["signals"]
    if not isinstance(signals, dict) or not signals or not signals.keys() <= _GROUPS.keys():
        raise ValueError("Expected at least one known candidate group")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 1
           for x in signals.values()):
        raise ValueError("Expected absolute correlations in [0, 1]")
    keys = ("round", "policy", "oof", "signals", "action", "reason")
    records = [{k: row[k] for k in keys if k in row} for row in history]
    data = json.dumps({"groups": _GROUPS, "history": records}, ensure_ascii=False, allow_nan=False)
    body = json.dumps({
        "model": model.strip(), "temperature": 0, "max_tokens": 1024,
        "messages": [{"role": "system", "content": _PROMPT}, {"role": "user", "content": data}],
    }).encode("utf-8")
    conn, path = _endpoint()
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    key = os.getenv("RSI_API_KEY")
    if key:
        if not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
            raise ValueError("Invalid RSI_API_KEY format")
        headers["Authorization"] = "Bearer " + key
    # Direct connection. Never inherit a proxy or follow a redirect with a bearer token.
    try:
        conn.request("POST", path, body=body, headers=headers)
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Meta model returned HTTP {response.status}")
            raw = response.read(1_048_577)
            if len(raw) > 1_048_576:
                raise ValueError("Meta response exceeds 1 MiB")
    finally:
        conn.close()

    reply = _parse(raw.decode("utf-8"))
    choices = reply.get("choices") if isinstance(reply, dict) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("Expected exactly one Meta response")
    choice = choices[0]
    message = choice.get("message")
    if choice.get("finish_reason") not in (None, "stop") or not isinstance(message, dict):
        raise ValueError("Incomplete Meta response")
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("Expected JSON text in message.content")
    result = _parse(content)
    if not isinstance(result, dict) or set(result) != {"action", "reason"}:
        raise ValueError("Meta must return exactly action and reason")
    action, reason = result["action"], result["reason"]
    if not isinstance(action, str) or action not in signals:
        raise ValueError("Meta selected an unavailable feature group")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Meta must explain its decision")
    usage = reply.get("usage") or {}
    if not isinstance(usage, dict):
        raise ValueError("Invalid Meta usage")
    counts = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
              if k in usage and type(usage[k]) is int and usage[k] >= 0}
    return action, reason.strip(), counts
