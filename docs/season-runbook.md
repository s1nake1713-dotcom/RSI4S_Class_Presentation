# 长时竞赛的运行与复核

本页描述首轮实验。精确复现首轮需要使用[当时的代码版本](https://github.com/s1nake1713-dotcom/RSI4S_Class_Presentation/tree/1bbe6b93bec591bdbdf3eef0be81cefa33361f53)。当前版本请先按本页准备环境和数据，再使用[新版运行与验收说明](season-goals.md)中的命令。

[两场实测](season-results.md) · [工作台配置](../research/README.md) · [计时与封榜代码](../research/season.py)

竞赛模式是工作台的独立命令行入口。它复用 Decisions、语言模型进程、Python 沙箱与 API 索引。自定义赛题还需要数据适配与评分程序。仓库不分发原始赛题数据、权重、测试标签或逐样本预测。演示页面可离线打开，播放时不消耗推理资源。

## 模型看到了什么

- [初始问题和角色提示](../research/season_brain.py)描述数据、评分方向、输入输出接口和资源限制。没有预先指定学习器，没有载入上一场实验、固定基线实现、常规搜索配置或其分数。模型自己提及某个类后，程序可以补全它的导入或查询该类的参数名。
- Planner、Meta、Task 和 Reviewer 共用一个 Qwen3-1.7B。先规划，再提假设、选择实验、写 Python。H 还要在看到本轮公榜分数前选定入选比例。程序先做训练内小试，运行通过且输出合格后自动提交到离线公榜。小试分数没有单独的淘汰门槛。失败后模型有一次修复机会。
- 默认使用同一赛程最近七轮的实测证据和最近两条模型复盘。部分轮次会提供本场最佳程序。每六轮提供一次独立提案机会，提案阶段不读取历史得分。连续三轮未提高或到第四轮的倍数时，常规提案提示会要求考虑换方向。每三轮的第一轮和修复时使用较短的函数形式。具体算法和参数仍由模型填写。不能把每次换向都解释成模型自发发现。
- 执行器固定单进程、数值线程上限 1、5 GiB 地址空间、18 秒小试和 100 秒完整调用上限。沙箱隔离网络、宿主文件、测试标签和其他实验。显式传入的 n_jobs、nthread 必须为 1，n_estimators 关键字参数限定为 1 到 400 的整数字面量。这条语法检查无法统计所有嵌套模型的总树数。总预算由外层墙钟执行。
- Reviewer 的复盘是模型原文。以运行代码、返回数组和独立评分为准。网页中的策略切换标记按有效轮程序的类名变化推断，只用于导航。格式整理或子程序引用不等于真正执行了相应方法。

## 环境

使用 Linux x86-64、Python 3.12 和可用的 bubblewrap、用户命名空间、libseccomp。控制器环境按仓库 requirements.txt 安装。推理与 VCC 评分另用有 CUDA 的环境，本次使用 torch 2.9.1、transformers 4.57.3、numpy 1.26.4、scipy 1.13.1、pandas 2.2.2 和 h5py 3.11.0。需要准备 CPU 版 xgboost-cpu 3.0.4 的可信安装目录，包含 xgboost 和 xgboost_cpu.libs。不要把自定义包或未检查的目录挂载进沙箱。

在仓库根目录开始。以下示例均读取本机已有材料，无下载步骤。输入路径为占位符。选择能容纳评分器的空闲设备，同时运行两套 VCC 评分器会占用较多显存。

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD"
export MAT_PLANNER_PYTHON=/path/to/planner/bin/python
export MAT_PLANNER_MODEL=/path/to/Qwen3-1.7B
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="$PWD/.venv/bin/python"
VCC=/path/to/2025-archive
CERN=/path/to/atlas-higgs-challenge-2014-v2.csv.gz
mkdir -p .local
mkdir .local/competition
cd .local/competition
ln -s /path/to/trusted-xgb-install xgb
```

[Arc 2025 文件说明](https://github.com/ArcInstitute/arc-virtual-cell-atlas/blob/main/virtual-cell-challenge/README.md)中三个划分分别放入 train、validation、test。每个子目录放置对应的 adata 和 pert_counts 文件。例如训练目录含 adata_Training.h5ad 和 pert_counts_Training.csv。分组表在训练时用于读取元数据。测试观测文件留到封榜后。H 使用 [CERN 原始归档](https://opendata.cern.ch/record/atlas-328)。它包含全套标签，数据转换由可信宿主执行，模型只收到训练数组和无标签输入。

```bash
"$MAT_PLANNER_PYTHON" -m research.season_inputs H --source "$CERN"
"$MAT_PLANNER_PYTHON" -m research.season_inputs V --source "$VCC"
```

## 启动、观察、恢复

以下为顺序运行示例。实测把四个长时进程放在独立终端并行运行，固定基线先各跑一次。每个任务的 Agent 和常规搜索使用相同的 10,800 秒上限，独立计时。模型加载、推理、失败、修复、评估和复盘消耗预算。常规搜索没有语言模型推理成本。比较时间上限不代表比较相同 GPU 时长、能耗或提交次数。

```bash
for task in V H; do
  for arm in fixed agent search; do
    "$PY" -m research.season "$task" "$arm" --root official --seconds 10800 --seed 1091
  done
done
"$PY" -m research.season_status --root official
"$PY" -m research.season_status --root official --json
```

可在独立终端查看状态。每组有互斥锁、启动配置、整轮检查点、调用记录、领先预测与封榜文件。断线不影响由终端复用器托管的任务。进程异常退出时用同一命令恢复，截止时间沿用首次启动时间，停机也消耗预算。只恢复已完整写入的轮次，未落盘的生成、执行状态和修复路径可能丢失。代码指纹或预算变化时拒绝续跑。新实验应另建目录。

## 选模和测试

[常规搜索](../research/season_search.py)先重放历史 12 组参数，再按固定种子独立采样，不读取榜单反馈。V 在相同验证组预测上去重，H 在相同入选集合上去重。三个方法分别取本组公榜最高，平分选择更早的轮次。另按双方有效提交数的较小值锁定前缀最佳作为补充比较。保留纯 Agent 结果，避免把回退基线冒充模型贡献。

```bash
"$PY" -m research.season_seal seal --root official
"$MAT_PLANNER_PYTHON" -m research.season_inputs H --source "$CERN" --sealed official/choices.json
"$MAT_PLANNER_PYTHON" -m research.season_inputs V --source "$VCC" --sealed official/choices.json
"$PY" -m research.season_seal evaluate --root official
"$PY" -m research.season_audit --root official --source "$CERN"
"$PY" -m research.season_quality --root official --jobs 4
"$PY" -m research.season_export --root official
```

封榜核对时限、去重、代码、预测摘要和公榜复算，生成 choices.json。测试只给已锁定的预测计分，完全相同的预测与阈值复用评估。H 的独立校验按原始 EventId 关联提交，用另一套实现复算 AMS。最终文件有 final.json、audit.json、压缩记录和 index.html。只分享人工检查过的输出。若没有合格提交或缺少必要对照，不能宣称任务成功。

[虚拟细胞输出复核](../research/season_quality.py)在赛后重跑已计分的 Agent 程序，优先用封存的原始预测核对摘要。公榜全零、所有元素绝对值不超过 10⁻⁶、所有列在各组间的极差均不超过 10⁻⁶，或者无法取得与原摘要一致的预测，均不计入有效成绩。阈值是赛后加入的。原始公榜分保存在排除记录的 raw_score 字段中，原有决策、时间和反馈不改写。若复核改变胜者，或已锁定的 Agent 测试预测未通过质量检查，导出会中止。不能在看过测试分后改选另一个方案。

只想查看本次记录，可直接下载 [HTML](season-demo.html) 后打开。也可以在配置好依赖的仓库根目录，使用已发布的记录重新生成页面。

```bash
mkdir -p .local/replay
cp docs/examples/season-evidence.json.gz .local/replay/evidence.json.gz
.venv/bin/python -m research.season_export --root .local/replay --render-only
```

## 两项本地评分约定

V 由 150 个训练组构建匿名数据，读入公开分组文件的样本数和测量深度摘要，以及训练对照的统计量。跨组对照特征共 304 维。程序同时预测 50 个验证组和 100 个匿名测试组，仅前 50 组参与反馈。本次对所有组统一截断到 [0,12]，与早期越界即拒收的试跑口径不同。评分器以固定种子 48193 从训练记录重采样，再按目标均值缩放。PDS 以相对对照的 L1 距离排序。DES 以秩和统计和 BH 校正比较变化集合，对并列的修正只处理零值。PDS 和 DES 计算相对常数基线的剩余提升比例，MAE 计算相对误差降幅。三项分别截零后平均。它可能奖励不能区分不同组的输出，必须同时检查分项与输出分布。该复赛无法换算成官方排名。[官方指标说明](https://arcinstitute.org/news/behind-the-data-virtual-cell-challenge)

H 用原始 t、b、v 划分。训练中提供 30 个观测量、标签及权重，55 万行待测数据只含观测量，公私榜混排。取分数最高的指定比例，按该划分的 KaggleWeight 汇总选中信号 s 和背景 b，计算 √{2 × [(s + b + 10) × ln(1 + s/(b + 10)) − s]}。10 万条公开验证反馈与 45 万条测试各自计分。训练内小试使用固定的 30,000 条拟合和 12,000 条验证，按样本量折算权重。小试估计不能替代原榜评分。
