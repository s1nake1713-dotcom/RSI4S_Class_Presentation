"""Map user constraints into the adapter's declared search space."""
import re
import unicodedata


def material_params(request, choose):
    text = unicodedata.normalize("NFKC", request).replace("﹣", "-")
    text = re.sub(r"(?:保持)?(?:层数|半径|结构)(?:和(?:层数|半径|结构))?(?:不变|固定)", "", text)
    if re.search(r"不调|不改|排除|禁止|保持.{0,5}(?:不变|固定)|同时调整|不含|只有.{0,2}层结构", text):
        raise ValueError("请用正向约束描述可改动的元素和层位，例如「只调整最外层 Er」。每次只改一个比例。")
    pairs = re.findall(r"(?<![.\d])(\d{3,4})\s*(?:nm|纳米)?\s*(?:[-–—~至到]|和)\s*(\d{3,4})(?![.\d])", text, re.I)
    if len(pairs) > 1 or (not pairs and re.search(r"\d+\s*(?:nm|纳米)|\d{3,4}\s*(?:波段|附近)", text, re.I)):
        raise ValueError("每次只支持一个明确的波段。请写出上下界，例如 300–450。")
    band = list(map(int, pairs[0])) if pairs else [300, 450]
    if not (250 <= band[0] < band[1] <= 1000 and band[1] - band[0] >= 25):
        raise ValueError("波段上下界须在 250 到 1000 之间，宽度至少为 25。")
    limits = re.findall(r"(-?\d+(?:\.\d+)?)\s*(?:个?百分点|%)", text)
    if len(limits) > 1 or re.search(r"浓度.{0,3}(?:小于|低于|不超过|至少)|调(?:到|至)|增至|降至|最多加|只增|只减", text):
        raise ValueError("当前支持以原方为中心的单项变化范围，请写「最多调整 5 个百分点」等。")
    if "%" in text or ("百分点" in text and not limits):
        raise ValueError("请用整数个百分点指定绝对调整范围，例如「最多改 5 个百分点」。")
    limit = float(limits[0]) if limits else 10
    if not limit.is_integer() or not 1 <= limit <= 30:
        raise ValueError("单项调整范围须为 1–30 个整数百分点。")
    elements = [e for e, zh in [('Yb','镱'),('Nd','钕'),('Er','铒')]
                if zh in text or re.search(rf"(?<![A-Za-z]){e}(?![A-Za-z])", text, re.I)]
    if len(elements) > 1 or re.search(r"内壳|第[一二三四五\d]层|中间层|壳\s*\d|双层分掺|三层共掺", text):
        raise ValueError("可选核心层、最外层或不限层位，可指定单个元素 Yb、Nd、Er。")
    core, outer = bool(re.search("核心|内核|最内|核层", text)), "外层" in text or "外壳" in text
    if core and outer:
        raise ValueError("请指定一个可调整层位，或省略层位。")
    opts = {"max":"增强、提高目标波段发光强度", "min":"降低、抑制该波段发光强度"}
    suppress = re.search(
        r"(?:降低|减弱|抑制|压低|减小|减少|削弱)(?!误差)[^，,。；;]{0,36}"
        r"(?:强度|亮度|发光|荧光|辐射|信号|波段)|更暗|暗些|最弱|suppress|dimmer", text, re.I)
    explicit = "min" if suppress else "max"
    direction = choose("Task", "识别用户的发光调节目标。未提及降低发光时选增强。", opts, explicit)
    if re.search(r"更亮|增强|变亮|发光更强|提升亮度|最亮|增亮", text):
        direction = "max"
    elif explicit == "min":
        direction = "min"
    return dict(band=band, limit=int(limit), element=elements[0] if elements else "any",
                layer="core" if core else "outer" if outer else "any", direction=direction,
                preset="mixed" if re.search("两层|双层|混掺", text) else "split")


def materials(request, choose):
    p = material_params(request, choose)
    layer = {"core":"核心层", "outer":"最外层", "any":"各层"}[p["layer"]]
    element = p["element"] if p["element"] != "any" else "Yb、Nd 或 Er"
    goal = "提高" if p["direction"] == "max" else "降低"
    task = (f"以{('双层共掺' if p['preset']=='mixed' else '三层分掺')}示例为起点，"
            f"筛选{layer}的 {element} 单项改动。每次最多调整 {p['limit']} 个百分点，"
            f"目标是{goal} {p['band'][0]}–{p['band'][1]} 波段的预测强度。")
    return p, task


def battery(request, choose):
    if re.search("寿命|充电策略|配方|热失控|剩余电量", request):
        raise ValueError("当前电池工具仅支持按充电后弛豫曲线估计同一诊断周期的放电容量。")
    return {}, "按电芯检查留出数据上的放电容量估计，按化学体系输出误差和逐条预测。"
