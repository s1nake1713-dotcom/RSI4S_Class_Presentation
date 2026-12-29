"""Prompt contracts for the programmable research loop. No model catalog."""
from functools import lru_cache
import inspect
import re
import textwrap

import numpy as np


def profile(lab):
    X, y = lab.X, lab.y
    center = X - X.mean(axis=0)
    target = y - y.mean()
    scale = np.linalg.norm(center, axis=0) * np.linalg.norm(target)
    corr = np.divide(center.T @ target, scale, where=scale > 0, out=np.zeros_like(scale))
    signals = "、".join(f"{i} {lab.columns[i]} ({corr[i]:+.3f})"
                       for i in np.argsort(-np.abs(corr))[:4] if scale[i])
    return (f"训练矩阵 {len(y)} 行 × {X.shape[1]} 列。y 的最小值、中位数、最大值分别为 "
            f"{min(y):.4g}、{np.median(y):.4g}、{max(y):.4g}。"
            f"与 y 的绝对 Pearson 相关性靠前的列为 {signals or '无'}。")


def context(lab, spec, objective, summary, include_columns=True):
    columns = ", ".join(f"{i}={name}" for i, name in enumerate(lab.columns))
    features = f"X 和 Q 的列号从 0 开始：{columns}\n" if include_columns else ""
    return (f"交付目标：{objective}\n{lab.guidance}\n{summary}\n"
            f"{features}"
            f"用开发集 {spec['metric']} 选模，越{'低' if spec['lower'] else '高'}越好。")


@lru_cache(maxsize=1)
def api_index():
    from sklearn.utils import all_estimators
    return dict(all_estimators())


def lookup(instruction):
    """Resolve model-requested names against installed APIs, never import model text."""
    index = api_index()
    notes = []
    for name in dict.fromkeys(re.findall(r"\b[A-Z]\w*[a-z]\w*\b", instruction, re.ASCII)):
        cls = index.get(name)
        if cls is not None:
            module = ".".join(cls.__module__.split(".")[:2])
            parameters = ", ".join(inspect.signature(cls).parameters)
            notes.append(f"from {module} import {name}\n可用参数名（只传必要参数） {parameters}")
        elif name.endswith(("Regressor", "Regression")):
            notes.append(name + " 不在 sklearn 中。请自己改用可用的 sklearn 算法。")
        if len(notes) == 3:
            break
    return "\n".join(notes)


def diagnostic(info, feedback, classification=False):
    if classification:
        return (f"{info}\n基准验证结果：{feedback}\n选一个具体英文特征名，提出一个比较各类别特征均值的问题。"
                "只输出一句疑问句，不写代码，不报告结果。")
    return (f"{info}\n基准验证结果：{feedback}\n"
            "选择一个具体特征，明确写出英文列名，问它与 y 的相关性如何。"
            "只输出一句中文疑问句，不要给结论、代码或预测。")


def focus(columns, instruction):
    matches = [i for i, name in enumerate(columns)
               if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", instruction, re.ASCII)]
    return matches[0] if len(matches) == 1 else None


def methods(code):
    names = re.findall(r"\b[A-Z][a-zA-Z0-9_]+(?=\s*\()", code)
    return list(dict.fromkeys(n for n in names if not n.endswith("Error")))


def program_prompt(info, history, instruction, analysis, classification=False):
    if analysis:
        contract = (
            "寻找与预测有关的线索。只用 numpy 计算所要求的统计量，所有计算限制在 5 行内，不做显著性检验。"
            "明确写出所选列的真实名称，勿将某列等同于一整组特征。"
            "实现 def analyze(X, y): 返回至多 5 个键的小字典，值为有限的 Python float。"
            "避免除以零。不引入任何未经测量的样本。"
        )
    else:
        contract = (
            "Write a high-quality regression experiment to minimize held-out prediction error. "
            "Follow the latest instruction. Unless the user specified a method, prioritize strong "
            "nonlinear ensembles in sklearn.ensemble for tabular data. Choose the estimator, feature "
            "engineering and parameters yourself. Avoid polynomial expansion due to memory constraints. "
            "Implement def predict(X, y, Q): fit on X, y and return ONLY model predictions for Q "
            "as a 1D numpy array of length len(Q) in y units. Q is a 2D array with the same columns as X. "
            "Do not split or evaluate. Use one CPU, random_state=42 where applicable, "
            "within 25 seconds and 2 GiB. No pandas, xgboost or lightgbm installed."
        )
    if classification:
        if analysis:
            contract += "y 是类别编号。返回以 str(int(c)) 为键、该类别统计量为值的字典，不对类别编号求相关。"
        else:
            contract = (
                "Write one sklearn classifier for tabular data. Choose its algorithm and parameters. "
                "Use a new classifier class if the experiment requires different methods. "
                "Implement def predict(X, y, Q): fit only on X and y, return model.predict(Q), "
                "a 1D array of class IDs in the same encoding as y, NOT probabilities. "
                "Q has the same columns as X. No train/test split. Use one CPU, random_state=42 "
                "when supported. 25 seconds, 2 GiB, sklearn and numpy only."
            )
    return (f"{info}\n{history}\n本次实验要求：{instruction}\n{contract}\n"
            "X 是二维只读 numpy 数组，y 是一维只读 numpy 数组。仅提供 numpy、scipy 和 sklearn 1.7。"
            "只完成函数体，所有导入放在函数内部。禁止读写文件、网络、外部程序。"
            "用 15 行内的 Python 完成。不要重复定义函数，不要写示例或注释，直接返回结果。")


def unpack(text, function):
    """Extract a source block without evaluating or importing any of it."""
    match = re.search(r'(?m)^[ \t]*' + chr(96)*3 + r'(?:python3?|py)?[ \t]*\n', text, re.I)
    if not match:
        match = re.search(r"(?m)^(?=import |from |def )", text)
    if not match:
        return text.strip()[:240], ""
    idea = " ".join(text[:match.start()].split()).strip("*# ")[:240]
    source = text[match.end():].split(chr(96)*3)[0]
    source = "\n".join(s.rstrip() for s in textwrap.dedent(source).strip().splitlines()) + "\n"
    return idea or f"运行生成的 {function} 函数。", source


def review_prompt(info, history, previous, can_stop, can_check, classification=False):
    modes = "NEXT 后写新的 sklearn 回归器类名和具体修改理由，紧扣最近的结果"
    if classification:
        modes = "NEXT 后选择新的 sklearn 分类器类名和具体修改理由，紧扣最近的结果"
    if can_check:
        modes += "，或 CHECK 指出还需用 numpy 对训练数据核查什么"
    if can_stop:
        modes += "，或 STOP 给出停止的依据"
    return (f"{info}\n开发实验实测记录如下。\n{history}\n"
            f"上次程序：\n{previous}\n"
            "根据最后一条记录给出下一步实验指令，说明误差或报错与调整的关系。"
            "不改变用户的目标和数据划分，只决定预测方法。不要照抄上次的做法。除非用户指定方法，优先探索 sklearn.ensemble 内尚未用过的非线性集成模型。"
            "仅使用 sklearn、scipy 和 numpy，不安装其他库。若分析报错，优先 CHECK 修复。"
            f"只输出一行中文，80 字内。{modes}。")


def action(reply, can_stop, can_check):
    text = " ".join(reply.replace("*", "").strip("# ").split())[:360]
    kind = re.match(r"^(STOP|CHECK|NEXT)\b", text, re.I)
    command = kind.group(1).upper() if kind else "NEXT"
    detail = text[kind.end():].lstrip(" ：:，-") if kind else text
    if command == "STOP" and not can_stop:
        return "NEXT", "尚未完成反馈后的复验。根据最新诊断设计不同的模型或特征。"
    if command == "CHECK" and not can_check:
        return "NEXT", "诊断次数已用完，请结合已有结果改进代码。" + detail
    return command, detail or "根据诊断修改实验，给出不同的实现。"

def repair_prompt(info, failed, analysis, kind):
    prior = failed["code"][:1800]
    contract = ("只用 numpy 分析 X,y，返回小字典。" if analysis else
                "X 和 Q 同列，y 一维。只在 X,y 拟合，返回 Q 的一维预测。"
                + ("分类任务返回类别编号。" if kind == "classification" else "回归任务返回实数。"))
    return (f"{info}\n上一次程序没有完成。实验目标：{failed['instruction'][:350]}\n"
            f"程序原文：\n{prior}\n实际诊断：{failed['feedback']}\n"
            "你是程序修复员。对照诊断纠正原程序；如遇重复，请实质改变算法或特征。"
            "保留用户的硬性要求。只能用 numpy、scipy、sklearn，不要读写文件。"
            "只写完整函数体，含必要的导入，使用少量合法参数，不给示例或注释。" + contract)


def import_hint(error):
    match = re.search(r"NameError: name '([A-Za-z0-9_]+)' is not defined", error)
    if match:
        cls = api_index().get(match[1])
        if cls is not None:
            return f"from {'.'.join(cls.__module__.split('.')[:2])} import {cls.__name__}"
    return ""
