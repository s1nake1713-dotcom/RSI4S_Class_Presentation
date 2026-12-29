"""Unscored dry runs of generated predict functions on training rows only."""

from difflib import get_close_matches
import inspect
import re

import numpy as np

from . import design, sandbox


def _sample(X, y, kind, size=128):
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if X.ndim != 2 or y.shape != (len(X),) or not len(y):
        raise ValueError("预检需要非空训练矩阵 X[n,d] 和数值标签 y[n]。")
    if kind not in ("regression", "classification"):
        raise ValueError("未知的预测任务类型。")
    order = np.random.default_rng(0).permutation(len(y))
    if kind == "classification":
        # Keep rare labels even if the number of classes exceeds the row budget.
        first = np.unique(y[order], return_index=True)[1]
        order = np.concatenate((order[first], np.delete(order, first)))
        size = max(size, len(first))
    train = np.sort(order[:size])
    # On tiny tasks reuse training rows for the shape check. Never score these.
    query = order[-min(7, max(1, len(train) // 3)):]
    return X[train], y[train], X[query]


def _trial(code, X, y, kind, checks):
    train, target, query = _sample(X, y, kind)
    checks.append(f"从训练数据取 {len(target)} 行作拟合输入、{len(query)} 行试预测，不计分。")
    try:
        pred, calls = sandbox.probe(code, train, target, query)
    except sandbox.SandboxError as exc:
        # A valid neighbor count or PCA dimension can exceed the probe size.
        # Retry once only when the training data can support the requested size.
        match = re.search(r"\b(n_neighbors|n_components)\s*=\s*(\d+)\b", str(exc))
        if not match or "n_samples" not in str(exc):
            raise
        size = int(match[2])
        if not len(target) < size <= min(1024, len(y)):
            raise
        train, target, query = _sample(X, y, kind, size)
        checks.append(f"{match[1]} 超过初次试跑样本数，扩至 {len(target)} 行重试一次。")
        pred, calls = sandbox.probe(code, train, target, query)
    return pred, calls, target


def _suggest(error, calls):
    """Consult only trusted installed sklearn classes, never import model text."""
    if "No module named 'sklearn." in error:
        return "检查 sklearn 子模块路径，使用当前版本支持的导入路径。"
    if "No module named" in error:
        return "只用 numpy、scipy 和 sklearn，无需安装其他包。"
    if "resource limit" in error or "timeout" in error or "MemoryError" in error:
        return "减小模型或特征维度，只用一个 CPU，检查循环能否结束。"
    if "define predict" in error or "number per" in error or "JSON" in error:
        return "定义 predict(X, y, Q)，返回长度为 len(Q) 的一维有限数值数组。"
    if "n_neighbors" in error and "n_samples" in error:
        return "将 n_neighbors 限制为不大于 len(X) 的正整数。"
    if "read-only" in error or "read only" in error:
        return "输入只读，如需原地修改请先调用 .copy()。"
    if not re.search(r"ImportError|NameError|TypeError|AttributeError|InvalidParameterError", error):
        return "按报错行检查输入、参数和返回值。"

    index = design.api_index()
    words = re.findall(r"\b[A-Z]\w+\b", error, re.ASCII)
    name = next((word for word in words if word in index), None)
    if not name and calls and "TypeError" in error:
        name = calls[-1]["name"]
    if not name:
        for word in words:
            if not word.endswith("Error"):
                match = get_close_matches(word, index, n=1, cutoff=.75)
                if match:
                    name = match[0]
                    break
    cls = index.get(name)
    if cls is None:
        return "核对 sklearn 类名、导入路径以及方法参数，删除不支持的关键字。"
    module = ".".join(cls.__module__.split(".")[:2])
    method = re.search(r"\.(fit|fit_transform|transform|predict|predict_proba|partial_fit)\(", error)
    target = getattr(cls, method[1], None) if method else None
    if target is not None:
        params = [p for p in inspect.signature(target).parameters if p != "self"]
        return f"核对当前接口 {name}.{method[1]}({', '.join(params)})，删除不支持的参数。"
    if "has no attribute" in error:
        methods = [m for m in ("fit", "transform", "predict", "predict_proba") if hasattr(cls, m)]
        return f"{name} 可用方法有 {', '.join(methods)}。"
    params = ", ".join(inspect.signature(cls).parameters)
    return f"请核对 from {module} import {name}，构造参数有 {params}。"


def check(code: str, X, y, kind: str = "regression") -> dict:
    """Return bounded diagnostic evidence, never a score or a security attestation."""
    checks, calls = [], []
    try:
        pred, calls, target = _trial(code, X, y, kind, checks)
        checks.append("隔离试跑通过，预测是一维有限数值且行数匹配。")
        if kind == "classification":
            if not np.isin(pred, np.unique(target)).all():
                raise ValueError("分类须返回训练数据中的数值类标，请用 predict(Q)，勿返回概率或类别索引。")
            checks.append("返回的每个类标均属于训练类别。")
    except sandbox.SandboxError as exc:
        calls = list(exc.calls)
        tip = _suggest(str(exc), calls)
        return dict(ok=False, message=f"{str(exc)[:235]} {tip}"[:480], checks=checks, calls=calls)
    except (ValueError, TypeError, OverflowError) as exc:
        return dict(ok=False, message=str(exc)[:320], checks=checks, calls=calls)
    observed = list(dict.fromkeys(c["name"] + "." + c["method"]
                                  for c in calls if c["method"] != "__init__"))
    checks.append("观察到 " + "、".join(observed[:10]) + "。" if observed
                  else "未观察到 sklearn 拟合、变换或预测调用。")
    return dict(ok=True, message="小样本预检通过。" + checks[-1], checks=checks, calls=calls)
