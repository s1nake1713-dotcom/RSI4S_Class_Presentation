# 在相同时间内重跑两场竞赛

[新版结果](season-followup.md) · [首轮结果](season-results.md) · [数据准备、依赖和评测定义](season-runbook.md)

本轮使用相同的模型、数据和评分程序。固定基线只执行一次。正式组的两个 Agent 和两个常规搜索进程各有 10,800 秒，分别计时。追加的虚拟细胞组另有 10,800 秒，复用正式组的固定基线与搜索结果。两组不共享提案、错误记忆或最佳程序，分别报告。HiggsML 只跑一组新版 Agent。

## 在启动前确定目标

| 选项 | 对应任务 | 本次设置 |
| --- | --- | --- |
| `--max-mae` | 虚拟细胞 | 公榜 MAE ≤ 0.05。这个演示门槛约为上轮公榜均值基线 MAE 的 1.88 倍，可换成用户需要的上限。 |
| `--max-fraction` | HiggsML | 本次不加新限制，保持原有 1% 到 50% 区间。若实验处理量有限，可另设入选比例上限。 |
| `--pilot-cutoff` | HiggsML 的 Agent | 先记录模型提议，再在训练数据内部的小试上校准比例。每轮仍最多提交一个方案。 |

公榜负责选模。超过用户上限的有效实测保留原分，不进入推荐列表。另锁定不限制该指标时的最高分作为诊断，用于和上轮比较。测试结果不会改变推荐。若没有达标方案，报告应说明没有交付。上限不保证测试数据也能达标。

## 实验过程中发生了什么变化

1. **生成和修复。** [程序生成](../research/season_brain.py)取消容易被补全为注释的空赋值前缀，给出输入类型、输出形状、近期失败和模型自己点名的接口信息。[格式处理](../research/season_format.py)可以恢复明确的代码块与缩进，拒绝空实现和相互矛盾的程序。不会替模型选学习器。每轮保留一次修复机会，仍计入预算。
2. **提交前核验。** [沙箱](../research/sandbox.py)记录已经返回的拟合和预测调用，保留类名、行号、部分参数及样本权重是否传入。[声明检查](../research/season_claims.py)对照提案中的明确说法。发现矛盾就拒绝该次执行并提供修复反馈。语义不清、未识别到调用等情况标为未核实，可以保留数值结果。记录到操作也不能证明它提高了分数。只有已计分且提案和复盘都通过可观察项检查的文字复盘才会作为后续参考。模型仍能看到近期实测与错误。
3. **输出和目标检查。** [数值检查](../research/season_objective.py)在提交前筛掉虚拟细胞全零、绝对值均不超过 10⁻⁶、各列组间极差均不超过 10⁻⁶ 的结果。分别检查两段无标签输出，不查看任何测试真值。均值基线只作参照。HiggsML 要求至少 20 个不同的排序分。训练小试按 1% 到 50% 的比例逐点计算加权 AMS，对相邻三点按 1∶2∶1 平滑后选最大值。这个校准工具由人提供，最终比例可能与模型提议不同。
4. **追加组。** [单独的反馈入口](../research/season_retry.py)在累计两轮因逐列拟合而失败后换用矩阵回归的表述，明确说明 18,080 次拟合为什么不可行。它还把生成程序中的并行度整数字面量或 None 统一为 1，并记录改动。两项改动一起测试，不能单独归因。

## 运行

从[共用运行说明](season-runbook.md)完成环境配置和数据准备，工作目录中应只有训练和验证所需输入。使用新的运行目录。下列各命令可在独立终端中启动，按实际空闲资源指定 CUDA 设备。确保每个虚拟细胞评分器都有足够的独立显存。以下代码中的 PY、CERN 和 VCC 沿用共用说明中的变量。

```bash
"$PY" -m research.season V fixed --root official --max-mae .05
"$PY" -m research.season H fixed --root official
"$PY" -m research.season V search --root official --max-mae .05 --seconds 10800
"$PY" -m research.season H search --root official --seconds 10800
"$PY" -m research.season V agent --root official --max-mae .05 --seconds 10800 --seed 1091
"$PY" -m research.season H agent --root official --pilot-cutoff --seconds 10800 --seed 1091
"$PY" -m research.season_retry --root feedback --max-mae .05 --seconds 10800 --seed 1091
```

可用 `"$PY" -m research.season_status --root official` 查看已完成的轮次。追加组将目录改为 feedback。若进程异常退出，原命令重启沿用首次启动的截止时间。

## 封榜和复核

等所有进程写入 frozen.json 后再执行。追加组复用已有对照和 HiggsML 记录。两份 choices.json 都写入后，才准备测试真值。

```bash
set -eu
for arm in V_fixed V_search H_agent H_fixed H_search; do
  ln -s "../official/$arm" "feedback/$arm"
done
for d in official feedback; do
  "$PY" -m research.season_seal seal --root "$d"
done
"$MAT_PLANNER_PYTHON" -m research.season_inputs H --source "$CERN" --sealed official/choices.json
"$MAT_PLANNER_PYTHON" -m research.season_inputs V --source "$VCC" --sealed official/choices.json
for d in official feedback; do
  "$PY" -m research.season_seal evaluate --root "$d"
  "$PY" -m research.season_audit --root "$d" --source "$CERN"
  "$PY" -m research.season_quality --root "$d" --jobs 4
  "$PY" -m research.season_recheck --root "$d"
  "$PY" -m research.season_export --root "$d"
done
```

[逐份检查](../research/season_quality.py)重新执行虚拟细胞的已测程序，对照原预测摘要。[封榜复算](../research/season_recheck.py)核查各锁定程序的完整输出、调用记录及保存的预测得分。若重放与原始数组不一致，须区分封存数组的分数和程序的可复现性。

## 只复核报告数字

在仓库根目录运行以下命令。只需 Python 标准库，无需模型、GPU 或竞赛数据。它读取三份压缩记录，不执行其中的生成程序。

```bash
python -m research.season_compare docs/examples/season-evidence.json.gz \
  docs/examples/season-primary.json.gz docs/examples/season-feedback.json.gz
```

每轮最多修复一次，计为一次尝试。实验成功率使用通过复核的独立计分结果除以全部尝试，包含超时、重复、报错和截止时被中断的轮次。另列同一 MAE 门槛下的达标数。上轮的达标数由公榜记录事后统计，原先封榜方案保持不变。实测、达标、进入推荐和最终可复现是不同的检查步骤。
