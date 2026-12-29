"""Parse a private, user-supplied table and run supervised prediction on it.

No uploaded files, group identifiers or feature values are copied into a result.
Only numeric matrices are sent to the experiment worker.
"""
import csv
from dataclasses import dataclass
import io
import json
import math
import re
from time import perf_counter
import zipfile

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix, f1_score, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .lab_data import _predict

MAX_BYTES = 8 * 1024 * 1024
MAX_ROWS = 20_000
MAX_COLUMNS = 128
MAX_CELLS = 1_000_000
_MAX_FEATURES = 256
_MISSING = {"", "na", "n/a", "#n/a", "nan", "null", "none", "?"}
_SEED = 2026
_IDENTIFIER = re.compile(r"(?i:(^|[\W_])(id|uuid|index|key|serial|unnamed)([\W_]|$))"
                         r"|编号$|序号$|标识$|[a-z](?:ID|Id)$")


class _TableError(ValueError):
    """A safe, user-facing parse error that never quotes the source data."""


def _number(value):
    try:
        x = float(value)
    except ValueError:
        return None
    if not math.isfinite(x) or abs(x) > 1e30:
        raise ValueError("请检查无穷值或超出计算范围的数值。")
    return x


def _numeric(values):
    return any(values) and all(_number(v) is not None for v in values if v)


@dataclass(frozen=True)
class Table:
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def describe(self):
        fields = []
        for name, values in zip(self.columns, zip(*self.rows), strict=True):
            fields.append(dict(name=name, kind="numeric" if _numeric(values) else "categorical",
                               missing=values.count("")))
        return dict(rows=len(self.rows), columns=fields)


def _csv(data):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = data.decode("gb18030")
        except UnicodeDecodeError:
            raise ValueError("CSV 请使用 UTF-8 或 GB18030 编码。") from None
    if "\x00" in text:
        raise ValueError("CSV 不能包含二进制内容。")
    stream = io.StringIO(text, newline="")
    try:
        first = next((s for s in stream if s.strip()), "")
        if len(first) > MAX_COLUMNS * 164:
            raise ValueError("表头过长，请检查列名、列数和分隔符。")
        delimiter = max(",\t;", key=lambda d: len(next(csv.reader([first], delimiter=d))))
        stream.seek(0)
        return _collect(csv.reader(stream, delimiter=delimiter, strict=True))
    except csv.Error:
        raise ValueError("CSV 格式错误，请检查引号、列分隔符和单元格长度。") from None


def _xlsx(data):
    # Do not extract archive paths. Bound both the archive and the expanded cells:
    # even a small sheet can refer to one shared string many times.
    from openpyxl import load_workbook
    from openpyxl.xml import DEFUSEDXML

    if not DEFUSEDXML:
        raise _TableError("当前环境缺少 XLSX 安全解析依赖 defusedxml。")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            parts = archive.infolist()
            if (len(parts) > 512 or sum(p.file_size for p in parts) > 32 * 1024 * 1024
                    or any(p.flag_bits & 1 or p.compress_type not in (0, 8)
                           or p.file_size > max(1 << 20, 200 * p.compress_size) for p in parts)):
                raise _TableError("XLSX 文件过大、受密码保护或压缩异常。")
            if "xl/vbaProject.bin" in archive.namelist():
                raise _TableError("请上传不含宏的 XLSX 文件。")
        book = load_workbook(io.BytesIO(data), read_only=True, data_only=True, keep_links=False)
        try:
            sheet = book.worksheets[0]
            # Some spreadsheet writers emit incorrect dimensions. Check actual cells.
            sheet.reset_dimensions()
            return _collect(sheet.iter_rows(values_only=True), excel=True)
        finally:
            book.close()
    except _TableError:
        raise
    except Exception:
        raise _TableError("无法读取 XLSX，请检查文件格式或改用 CSV。") from None


def _collect(records, excel=False):
    columns, rows, characters = (), [], 0
    for i, record in enumerate(records, 1):
        if i > MAX_ROWS + 1 or len(record) > MAX_COLUMNS:
            raise _TableError("表格最多支持 20000 行数据、128 列。")
        row = [str(x).strip() if x is not None else "" for x in record]
        if not any(row):
            continue
        if not columns:
            if excel:
                while not row[-1]:
                    row.pop()
            if len(row) < 2 or any(not name or len(name) > 80 or not name.isprintable() for name in row):
                raise _TableError("请提供至少两个非空列名，每个列名限 80 个可打印字符。")
            if len(set(row)) != len(row):
                raise _TableError("表格包含重复列名，请修改后重新上传。")
            columns = tuple(row)
            continue
        if excel and not any(row[len(columns):]):
            row = row[:len(columns)] + [""] * max(0, len(columns) - len(row))
        if len(row) != len(columns):
            raise _TableError(f"第 {i} 行的列数与表头不一致。")
        characters += sum(map(len, row))
        if characters > 32 * 1024 * 1024:
            raise _TableError("表格展开后文本过大，请减少重复的长文本。")
        if any(len(x) > 512 for x in row) or (len(rows) + 1) * len(columns) > MAX_CELLS:
            raise _TableError("表格最多支持 100 万格，每格最多 512 个字符。")
        rows.append(tuple("" if x.casefold() in _MISSING else x for x in row))
    if not rows:
        raise _TableError("表格需要首行列名及后续数据。")
    return Table(columns, tuple(rows))


def read_table(name: str, data: bytes) -> Table:
    if not data or len(data) > MAX_BYTES:
        raise ValueError("请上传非空且不超过 8 MiB 的表格。")
    if name.lower().endswith(".csv"):
        return _csv(data)
    if name.lower().endswith(".xlsx"):
        return _xlsx(data)
    raise ValueError("请上传 CSV 或 XLSX 文件。")


def _split(y, groups, classification):
    """Assign intact groups, or stratify ungrouped classes. Never optimize scores."""
    rng = np.random.default_rng(_SEED)

    def random_roles(count):
        ids = rng.permutation(count)
        n = max(1, round(count * .2))
        roles = np.full(count, "train", dtype="<U10")
        roles[ids[:n]], roles[ids[n:2*n]] = "validation", "holdout"
        return roles

    if groups is None:
        if not classification:
            return random_roles(len(y))
        role = np.empty(len(y), dtype="<U10")
        for label in np.unique(y):
            ids = np.flatnonzero(y == label)
            if len(ids) < 3:
                raise ValueError("分类时每个类别至少需要 3 条记录，才能分别用于训练、验证和留出。")
            role[ids] = random_roles(len(ids))
        return role

    if not all(groups):
        raise ValueError("分组列有缺失，请补齐分组标识或更换分组列。")
    units, inverse = np.unique(groups, return_inverse=True)
    if len(units) < 3:
        raise ValueError("分组划分至少需要 3 个不同组。")
    # Require every class in training. Prefer representation on both evaluation
    # splits when group membership permits, but never divide a group.
    best, coverage = None, -1
    classes = len(np.unique(y)) if classification else 0
    for _ in range(64):
        role = random_roles(len(units))[inverse]
        if not classification:
            return role
        if len(np.unique(y[role == "train"])) < classes:
            continue
        k = sum(len(np.unique(y[role == part])) for part in ("validation", "holdout"))
        if k > coverage:
            best, coverage = role, k
        if k == 2 * classes:
            break
    if best is None:
        raise ValueError("保持分组独立时训练集无法覆盖全部类别，请增加独立组。")
    return best


def _features(table, rows, train, target, group):
    arrays, names, skipped = [], [], []
    target_idx = table.columns.index(target)
    labels = [row[target_idx] for row, fit in zip(rows, train) if fit]
    numeric_labels = _numeric(labels)

    def add(name, values):
        if len(names) >= _MAX_FEATURES:
            raise ValueError("类别展开后超过 256 个特征，请减少特征或合并稀疏类别。")
        names.append(name)
        arrays.append(values)

    for j, name in enumerate(table.columns):
        if name in (target, group):
            continue
        values = [row[j] for row in rows]
        seen = [v for v, fit in zip(values, train) if fit]
        levels = sorted(set(seen) - {""})
        # Prevent identifiers and direct copies of the outcome from entering X.
        numeric = _numeric(seen)
        if (len(levels) < 2 or _IDENTIFIER.search(name) or seen == labels
                or (numeric and numeric_labels and all(seen)
                    and all(float(a) == float(b) for a, b in zip(seen, labels)))):
            skipped.append(j + 1)
            continue
        key = f"c{j+1}_" + re.sub(r"\W+", "_", name)[:36]
        if numeric:
            numbers = np.array([_number(v) if v else None for v in values], dtype=float)
            valid = np.isfinite(numbers)
            observed = numbers[train & valid]
            if not np.ptp(observed):
                skipped.append(j + 1)
                continue
            numbers[~valid] = np.median(observed)
            add(key, numbers)
            if not valid[train].all():
                add(key + "_missing", (~valid).astype(float))
        elif len(levels) > 32 or len(levels) == sum(bool(v) for v in seen):
            skipped.append(j + 1)
        else:
            # Do not include raw category values in prompts or generated source.
            for k, level in enumerate(levels):
                add(f"{key}_cat{k}", np.array([v == level for v in values], dtype=float))
            if "" in seen:
                add(key + "_missing", np.array([not v for v in values], dtype=float))
    if not names:
        raise ValueError("没有可用特征，请检查是否只剩编号、常数、目标副本或高基数文本列。")
    return np.column_stack(arrays), names, skipped


def prepare(table: Table, target: str, kind: str = "auto", group: str = ""):
    if target not in table.columns:
        raise ValueError("请从表头选择要预测的目标列。")
    if group and (group not in table.columns or group == target):
        raise ValueError("分组列必须存在且不能与目标列相同。")
    if kind not in ("auto", "classification", "regression"):
        raise ValueError("请选择自动识别、分类或回归。")
    j = table.columns.index(target)
    valid = [(i, row) for i, row in enumerate(table.rows, 1) if row[j]]
    if len(valid) < 12:
        raise ValueError("至少需要 12 条目标值非空的记录。")
    ordinals, rows = zip(*valid)
    values = [row[j] for row in rows]
    numeric = _numeric(values)
    if kind == "auto":
        discrete = (not numeric or (all(float(v).is_integer() for v in values)
                                    and len(set(map(float, values))) <= max(2, min(10, len(rows)//5))))
        kind = "classification" if discrete else "regression"
    classification = kind == "classification"
    labels = []
    if classification:
        # Retain the original label text, including zero-padded category codes.
        labels = sorted(set(values), key=lambda v: (float(v), v)) if numeric else sorted(set(values))
        if not 2 <= len(labels) <= 50:
            raise ValueError("分类需有 2 到 50 个类别。连续数值请使用回归。")
        codes = {label: i for i, label in enumerate(labels)}
        y = np.array([codes[v] for v in values], dtype=float)
    else:
        if not numeric:
            raise ValueError("回归目标必须为数值，请检查格式或选择分类。")
        y = np.asarray(values, dtype=float)
    groups = None
    if group:
        index = table.columns.index(group)
        groups = [row[index] for row in rows]
    role = _split(y, groups, classification)
    train = role == "train"
    if not np.ptp(y[train]):
        raise ValueError("训练目标没有变化，请检查目标列或提供更多样本。")
    X, names, skipped = _features(table, rows, train, target, group)
    title = "分类" if classification else "回归"
    scheme = "按类别分层随机划分" if classification else "按行随机划分"
    if group:
        scheme = f"按第 {index+1} 列的 {len(set(groups))} 个组隔离"
    desc = (f"用户上传表格，第 {j+1} 列为{title}目标。剔除 {len(table.rows) - len(rows)} 条缺少目标的记录，"
            f"{scheme}（种子 {_SEED}）。训练 {train.sum()} 条，验证 {(role == 'validation').sum()} 条，"
            f"内部留出 {(role == 'holdout').sum()} 条。仅用验证集选模，留出集只做最终检查。"
            f"特征转换仅从训练集学习，展开后共 {len(names)} 列。")
    if skipped:
        desc += "跳过疑似编号、常数、目标副本或高基数文本所在列（从 1 计）：" + "、".join(map(str, skipped)) + "。"
    return TableLab(kind, X, y, role, np.array(ordinals), names, labels, desc, groups)


class TableLab:
    output_columns = ("target", "prediction")

    def __init__(self, kind, X, y, role, ordinals, names, labels, description, groups=None):
        self._units = None if groups is None else np.unique(groups, return_inverse=True)[1]
        self.kind, self.columns, self.description = kind, names, description
        self._role, self._ordinals, self._labels = role, ordinals, labels
        self._X, self._y = X, y
        train = role == "train"
        self.X, self.y = X[train], y[train]
        self._key = "error_rate" if labels else "mae"
        self.guidance = (
            f"这是 {len(labels)} 类分类，y 为 0 到 {len(labels)-1} 的整数类别编号，编号无大小关系。"
            "用分类器返回每条查询的类别编号，不返回概率。" if labels else
            "这是连续值回归，预测值须与 y 单位相同。"
        ) + ("数值缺失用训练中位数填补，类别按训练类别独热编码，未见类别为全零。"
             "每个样本等权。只允许用训练标签拟合。")
        self.spec = dict(
            id="TABLE", kind=kind, name="上传表格" + ("分类" if labels else "回归"),
            description="在用户上传的数据上训练和比较预测模型。", example="",
            lower=True, metric="错误率" if labels else "MAE",
            tools={"base": "标准化后拟合逻辑回归分类器。" if labels else "标准化后拟合岭回归。"},
        )

    def _metrics(self, truth, pred):
        if self._labels:
            ids = range(len(self._labels))
            if not np.isin(pred, ids).all():
                raise ValueError(f"分类预测必须是 0 到 {len(self._labels)-1} 的整数类别编号。")
            err = float(np.mean(pred != truth))
            f1 = f1_score(truth, pred, average="macro", labels=list(ids), zero_division=0)
            return dict(error_rate=err, accuracy=float(np.mean(pred == truth)), macro_f1=float(f1))
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            delta = pred - truth
            return dict(mae=float(np.abs(delta).mean()), rmse=float(np.sqrt((delta**2).mean())),
                        r2=float(r2_score(truth, pred)) if np.ptp(truth) else None)

    def _summary(self, metrics):
        if self._labels:
            return (f"错误率 {metrics['error_rate']:.2%}，准确率 {metrics['accuracy']:.2%}，"
                    f"宏平均 F1 {metrics['macro_f1']:.4f}。")
        r2 = f"{metrics['r2']:.5g}" if metrics["r2"] is not None else "未定义（实测值无变化）"
        return f"MAE {metrics['mae']:.5g}，RMSE {metrics['rmse']:.5g}，R² {r2}。"

    def _validation(self, pred):
        truth = self._y[self._role == "validation"]
        metrics = self._metrics(truth, pred)
        feedback = self._summary(metrics)
        if self._labels:
            errors = np.bincount(truth[pred != truth].astype(int), minlength=len(self._labels))
            if errors.max():
                feedback += f"真实类别 {errors.argmax()} 误判最多，共 {errors.max()} 条。"
        else:
            feedback += f"绝对误差的第 90 百分位为 {np.quantile(np.abs(pred - truth), .9):.5g}。"
        return dict(score=metrics[self._key], feedback=feedback, validation=metrics)

    def baseline(self):
        start = perf_counter()
        estimator = LogisticRegression(max_iter=500) if self._labels else Ridge(alpha=1.)
        model = make_pipeline(StandardScaler(), estimator)
        with threadpool_limits(limits=1):
            model.fit(self.X, self.y)
            pred = model.predict(self._X[self._role == "validation"])
        return dict(self._validation(pred), artifact=model, tool="base", elapsed=perf_counter() - start)

    def evaluate(self, fn):
        pred = _predict(fn, self.X, self.y, self._X[self._role == "validation"])
        return self._validation(pred)

    def finalize(self, base, selected, fn, out):
        hold = self._role == "holdout"
        Q, truth = self._X[hold], self._y[hold]
        with threadpool_limits(limits=1):
            ref = base["artifact"].predict(Q)
        pred = _predict(fn, self.X, self.y, Q) if fn is not None else ref
        metrics, baseline = self._metrics(truth, pred), self._metrics(truth, ref)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n",
                                          encoding="utf-8")
        # Fixed headers and numeric values only. Never emit input strings into CSV.
        with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["ordinal", "target", "prediction", "baseline"])
            values = (truth, pred, ref)
            if self._labels:
                values = tuple(vec.astype(int) for vec in values)
            writer.writerows(zip(self._ordinals[hold], *values, strict=True))
        with (out / "membership.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if self._units is None:
                writer.writerow(["ordinal", "role"])
                writer.writerows(zip(self._ordinals, self._role, strict=True))
            else:
                # Export only an internal unit number, never the uploaded group label.
                writer.writerow(["ordinal", "role", "unit"])
                writer.writerows(zip(self._ordinals, self._role, self._units, strict=True))
        details = ["ordinal 是上传表格去除空行后的数据序号，从 1 开始，表头不计。", self.guidance]
        if self._labels:
            ids = list(range(len(self._labels)))
            matrix = confusion_matrix(truth, pred, labels=ids)
            with (out / "confusion.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["target/prediction", *ids])
                writer.writerows([j, *row] for j, row in enumerate(matrix))
            mapping = dict(enumerate(self._labels))
            (out / "labels.json").write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
            details.append("类别编号见 labels.json。confusion.csv 行为实测类别，列为预测类别。"
                           "宏平均 F1 对所有类别等权，无样本且无预测的类别计 0。")
        return dict(summary="内部留出集" + self._summary(metrics), details=details,
                    metric=metrics[self._key], baseline=baseline[self._key],
                    metrics=metrics, baseline_metrics=baseline)
