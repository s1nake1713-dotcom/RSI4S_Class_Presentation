"""One entry per adapter. The execution loop does not dispatch on task IDs."""
from dataclasses import dataclass
import re

from . import battery, materials, intent


@dataclass(frozen=True)
class Entry:
    adapter: object
    understand: object
    keywords: str
    columns: tuple[str, str]

    @property
    def spec(self):
        return self.adapter.SPEC


TASKS = {e.spec["id"]: e for e in (
    Entry(materials, intent.materials, r"发光|更亮|外层铒|荧光|纳米颗粒|亮度|掺杂|上转换|波段|luminescen|upconversion|nanoparticle",
          ("target", "prediction")),
    Entry(battery, intent.battery, r"电芯|电池|放电容量|弛豫|充电|battery|discharge|relaxation",
          ("target_Ah", "prediction_Ah")),
)}


def route(request, choose, registry):
    explicit = [k for k in registry if re.search(r"(?<![A-Za-z0-9_])" + re.escape(k) + r"(?![A-Za-z0-9_])", request, re.I)]
    matched = [key for key, entry in registry.items() if re.search(entry.keywords, request, re.I)]
    if len(set(explicit + matched)) > 1:
        raise ValueError("一次请研究一个问题。可分别提交不同任务，再对照两份报告。")
    if len(explicit) == 1:
        return registry[explicit[0]]
    menu = {k: item.spec["description"] for k, item in registry.items()}
    menu["unknown"] = "其他问题，或缺少能判断任务的信息"
    selected = choose("Task", "将研究请求交给能解决该问题的一套工具，超出能力范围选其他。", menu,
                      matched[0] if matched else "unknown")
    if selected == "unknown" or (matched and selected not in matched):
        raise ValueError("无法匹配任务。请说明要预测的对象，或给出已接入任务编号 " + "、".join(registry) + "。")
    return registry[selected]
