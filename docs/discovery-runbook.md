# 让 Agent 自己查接口、记录失败和换方向

[双赛实测](discovery-results.md) · [上轮对照](season-followup.md) · [数据准备](season-runbook.md) · [目标与指标](season-goals.md)

## 用户给什么，模型决定什么

用户选择任务、提供本地数据和时间预算，并可设置验收条件。沿用虚拟细胞公榜 MAE ≤ 0.05、HiggsML 用训练集小试校准入选比例的设置。程序提供评分器、沙箱、检索工具和纠错机会。新模式通过命令行 `--discover` 开启。

1. **先问接口。** 模型先读目标、数据摘要和资源限制，生成计划和检索词。初始提示不包含学习器名称、对照组程序、旧成绩或调参范围。模型可以自己提出类名，也可以先描述所需能力，由工具返回匹配的类名。模型也可以跳过检索。
2. **核对输入输出。** [本地目录](../research/season_api.py)从安装的库中读取能力标签、构造参数及可用的预测方法。对额外安装的只读扩展，仅读取源码声明。检索结果只说明接口具备相应能力，无法保证运行时间、收敛或数据适配。检索词不作为导入路径，搜索不访问互联网。
3. **选择研究方向。** [Meta Agent](../research/season_discovery.py)查看返回的至多六个接口及简短说明。检索器保留相关性较高的结果，也从其余结果按固定种子抽样，避免总是看到相同的名字。模型可以使用检索结果、提出其他算法或写数值计算。模型提案中出现的已知类名可触发参数签名查询及导入补全。程序不替它填写模型超参数，单线程参数按资源限制调整并记录。
4. **执行并留证。** Task Agent 生成完整函数。沙箱先在训练集内部小试，随后执行全量预测。程序核对数值、维度、退化输出、重复提交、可识别的提案声明和验收门槛。一次尝试至多修复一次。重复、超时、目标形状不兼容、导入失败、声明不符等错误可触发二次检索和重新提案。两次检索仍算同一轮。时间预算包括模型推理和工具调用。
5. **识别重复失败。** 最近 6 轮有同一类最终错误至少两次，或某个接口在近 12 轮反复失败，系统会提醒模型换方向。连续 5 轮未刷新最佳结果也会收到提醒。检索时暂时降低相关接口的优先级。被降权的接口仍可由模型自主提出。程序决定何时提醒，模型决定具体做什么。
6. **检查哪些改变落到了实处。** 回放分开显示检索词、工具返回、提案、运行记录和实测结果。触发换向并不等于采用新方法。报告另数有明确前一轮方法、本轮改选、查到对应接口、沙箱记录该类拟合并获得独立分数的轮次。外层 Pipeline 和手写数学程序可能无法核实内部方法。这是保守的行为计数，不能据此断言换向带来了得分提升。

## 按相同预算运行

按[共用说明](season-runbook.md)配置控制器、推理环境、数据和只读依赖。使用空目录，预先准备训练与验证输入，保持测试真值隔离。以下变量与共用说明相同。每个长时进程需要独立计时，可在独立终端运行。实测中每个虚拟细胞评分器独占一张空闲 GPU。

```bash
"$PY" -m research.season V fixed --root official --max-mae .05
"$PY" -m research.season H fixed --root official
"$PY" -m research.season V search --root official --seconds 10800 --seed 1091 --max-mae .05
"$PY" -m research.season H search --root official --seconds 10800 --seed 1091
"$PY" -m research.season V agent --root official --seconds 10800 --seed 1091 --max-mae .05 --discover
"$PY" -m research.season H agent --root official --seconds 10800 --seed 1091 --pilot-cutoff --discover
"$PY" -m research.season_status --root official
```

六组均写入 frozen.json 后，先锁定再准备测试数据。使用相同环境运行检索审计，安装的包和 API 签名会影响查询结果。

```bash
set -eu
"$PY" -m research.season_seal seal --root official
"$MAT_PLANNER_PYTHON" -m research.season_inputs H --source "$CERN" --sealed official/choices.json
"$MAT_PLANNER_PYTHON" -m research.season_inputs V --source "$VCC" --sealed official/choices.json
"$PY" -m research.season_seal evaluate --root official
"$PY" -m research.season_audit --root official --source "$CERN"
"$PY" -m research.season_queries --root official
"$PY" -m research.season_quality --root official --jobs 4
"$PY" -m research.season_recheck --root official
"$PY" -m research.season_export --root official
```

[检索审计](../research/season_queries.py)从原始模型记录核对每轮查询、检索结果、提案、参数信息与实际调用。未完成的最后一轮计入尝试和时间，不纳入完整查询链统计。原始输入、测试标签、逐样本预测、模型权重和未脱敏的推理记录均留在运行环境。公开记录用于审阅执行过程。

## 用仓库内的记录复算汇总

在仓库根目录执行以下命令，只需要 Python 标准库和仓库内的三份压缩记录，无需模型服务、比赛数据或联网。

```bash
python -m research.season_discovery_report docs/examples/season-primary.json.gz docs/examples/season-feedback.json.gz docs/examples/discovery-evidence.json.gz
```

输出可与[本轮对照统计](examples/discovery-comparison.json)核对。程序检查锁定与开榜顺序、预算及验收配置，再逐轮计算有效数、达标数、重复失败和换向后实际完成拟合的记录。复算原始预测仍需上文的 Linux 环境和原始比赛数据。
