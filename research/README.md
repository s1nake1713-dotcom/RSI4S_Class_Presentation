# 科研工作台的运行与任务接入

## 环境与数据

在仓库根目录执行，参考环境为 Linux x86-64、Python 3.12。训练使用随仓库锁定的 NumPy、SciPy、scikit-learn 和 joblib。各任务第一次训练前准备相应数据。两套数据互相独立。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python public_data.py
.venv/bin/python -m research.prepare_data
```

- [材料数据](../public_data.py)使用官方 MAT_05 分卷中的公开 samples.sqlite，仅取已获标签的 D0 记录。
- [电池数据](prepare_data.py)从 ModelScope 取回 ENV_05 单个分卷，校验 SHA-256，从上游固定版本读取划分和选择器。只在 D0 对应的区间提取曲线和容量，写入 `.local/ENV_05_D0.npz`。下载分卷约 1.7 GB，首次准备需额外时间。已有对应文件时，可将原分卷、上游 splits.csv 与 source_templates.json 分别按 `ENV_05.tar.gz.part0000`、`pinned_splits.csv` 和 `pinned_templates.json` 放在 `.local/` 后再运行准备命令。来源与数据用途以[任务发布页](https://modelscope.cn/datasets/purshow/RSI4S-Bench)为准。

## 启动自然语言模式

另备课程专用推理环境。参考版本为 PyTorch 2.9.1 和 Transformers 4.57.3，权重为 [Qwen3-1.7B](https://modelscope.cn/models/Qwen/Qwen3-1.7B)。路径均可换成自己的绝对路径，权重目录的父目录应允许写入本项目缓存。

```bash
export MAT_PLANNER_PYTHON=/path/to/planner/bin/python
export MAT_PLANNER_MODEL=/path/to/Qwen3-1.7B
.venv/bin/python -m research.web --port 8765
```

网址包含每次启动生成的临时路径，服务仅绑定本机回环地址。在远端运行时，可通过 `ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 HOST` 建立隧道并打开终端打印的完整网址。界面的「MAT_05 专属工作台」保留原版手动配置和独立训练。完成任务后点击「全部文件 ZIP」，解压并打开 index.html 即可查看。若导出包包含 studio.html，可另行打开原材料试算页。

命令行直接使用同一套执行逻辑，输出目录需为新路径。

```bash
.venv/bin/python -m research.runner "帮我把颗粒做得更亮，只改外层铒，幅度别超5个百分点" --output runs/materials
.venv/bin/python -m research.runner "用弛豫曲线估计放电容量，比较新电芯上的误差" --output runs/battery
```

## 自主编程如何工作

网页在检测到模型与 Linux 隔离工具时默认使用「自主编程」。命令行可显式指定 `--mode autonomous`。如需复现原来从工具清单里选一项的两版流程，切到「固定流程」或指定 `--mode qwen`。未配置模型时可使用 `--mode rule` 和任务编号。

自主编程还需要 x86-64 Linux、glibc、`/usr/bin/bwrap`、libseccomp、可用的非特权用户命名空间和独立的训练虚拟环境。启动前在训练环境执行下面的测试，确认隔离测试实际运行并通过。受限系统可能禁用用户命名空间。

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_sandbox.py' -v
```

[编程循环](autonomous.py)将任务的输入输出协议与模型的研究决策分开。

1. **看数据**　解析用户的目标和约束。[任务数据接口](lab_data.py)固定训练、开发和内部留出数据，提供列号、单位、训练分布和基准验证结果。模型提出待查的问题，生成 `analyze(X, y)` 的函数体，读取分析结果。
2. **设计实验**　Meta 接收开发结果、残差诊断、上一段代码和执行错误。它可以指示重新建模、追加分析，或在完成两次不同的有效建模后停止。具体算法、特征处理和参数由生成模型给出。对用户明确点名的 sklearn 类，系统在首轮优先传递原始要求。
3. **查接口并写代码**　[工具层](design.py)查询当前环境实际安装的 sklearn 类和参数。框架提供函数签名和 NumPy 导入，按需把指名的分析列绑定为 x。Task 编写剩余 Python。每个 `predict(X, y, Q)` 在训练集拟合，返回按 Q 的行序排列的一维预测。Q 是待预测的特征矩阵。
4. **实际执行与修改**　每次调用都启动新的 [Linux 沙箱](sandbox.py)。隔离环境只提供 Python、数值库和本次所需矩阵，禁用网络和派生进程，内存上限 2 GiB。分析限 15 秒，每次预测限 25 秒。运行错误会反馈给模型。相同代码或完全相同的开发预测不会占用新的有效版本。单个研究请求最多 2 次分析、5 次建模尝试，其中最多保留 3 个不同的有效程序。
5. **交付**　基准与有效程序统一评分，平局保留较早版本。先写入 `selection.json` 再计算内部留出结果。若基准更好则保留基准。没有任何生成程序通过验证时，任务会显示失败。模型写的假设、修改理由可能与实际行为不同，核对时以源文件、运行状态和外部评分为准。

下载并解压 ZIP 后打开 `index.html`。在实验记录中切换步骤可以查看输入指令、代码、报错和分数。完整记录在 `decisions.json`、`experiments.json` 和 `events.jsonl`。每个有效版本保存配置、分数和程序摘要，生成程序胜出时另存 `winner.py`。请在隔离环境中执行生成代码。材料任务的 `candidates.csv` 与页面展示同一批已评估配方，电池任务另有 `battery_metrics.json` 与 `predictions/values.npy`。

## 固定流程如何工作

1. [任务注册表](registry.py)提供问题描述、执行器、参数解释函数和预测表的字段映射。Task 用请求匹配任务，解释约束并选择要分析典型样本还是最大偏差样本。系统据此生成 plan.json。
2. [执行器](runner.py)把基准工具写入 task.v0.json，读回配置，在当前任务已经准备好的开发划分上训练和验证。原始配置与结果分别保存。
3. Meta 读取开发反馈并选择下一版的工具项。候选由适配器声明，可根据开发反馈缩小范围。写出 task.v1.json，检查任务、参数、预算与工具名称，保留 task.diff。下一轮执行重新读取该文件。
4. 两版均有一次训练工具调用。按开发指标及方向选出版本，平局沿用原版。完成选模后才计算内部留出结果。报告和离线页面直接使用实际产物与记录。
5. Task 与 Meta 使用同一权重，分别构造上下文。语言模型按允许动作对应的单词元分数选择，决策原文与菜单见 decisions.json。程序负责数值约束、工具调用和报告排版，模型没有任意 Shell 权限。

## 当前能表达的需求

材料任务允许选择 250 到 1000 内宽度至少 25 的单个整数波段、提高或降低、三层分掺或双层共掺预设、核心或最外层、指定 Yb / Nd / Er，以及 1–30 个百分点的单项变化。默认值为 300–450、提高、三层分掺、不限层位和元素、10 个百分点。浓度以 1 个百分点为步长。原题以 300–450 为准。电池任务估计同一诊断周期的放电容量并报告各化学体系误差。两个适配器读取预置的公开数据，尚无任意文件上传、自动建新任务或跨任务经验迁移。

## 接入另一个已有任务

要接入可编程的标量预测任务，在 [lab_data.py](lab_data.py) 注册工厂，提供训练矩阵 X、目标 y、列名 columns、说明 description、单位 guidance，以及以下三个方法。

- `baseline()` 返回基准分数、诊断与私有产物。
- `evaluate(fn)` 管理开发划分，按需调用 `fn(X, y, Q)`，返回 score 和 feedback。不要向程序提供验证标签。
- `finalize(base, selected, fn, out)` 在选模完成后导出预测和结论。采用基准时 fn 为空。

两种模式共用问题注册和参数解析。固定流程还需在 `research/` 添加一个独立模块，见 [materials.py](materials.py) 和 [battery.py](battery.py)。不必改网页、启动器或版本循环。

| 接口 | 约定 |
|---|---|
| SPEC | id、name、example、description、metric、lower 和 tools，其中 base 为起始工具，另有至少一个可选工具 |
| prepare(params) | 载入任务数据、固定划分，返回只在本次运行内使用的状态 |
| describe(state) | 返回样本规模、划分及资源说明 |
| execute(state, tool) | 返回包含 score、feedback 和任务私有产物的字典，禁止使用留出结果改动配置 |
| proposals(state, run) | 可选。按第一轮开发反馈返回可修改的工具键 |
| finalize(state, runs, winner, out) | 按任务原生格式写入产物及 predictions.csv，返回 summary、details、metric、baseline；可另附专属交互页面 |

为任务提供 `understand(request, choose)`，返回参数字典与交付目标。将模块、解释函数、匹配表达式、CSV 的真值及预测列名封装成 Entry 并加入 TASKS。当前公共分析器适合能导出逐条标量预测的任务。接入图像分割或交互式模拟等其他输出类型时还需扩展分析器。用 `python -m unittest discover -s tests` 检查回归，第三个合成任务的示例见 [test_research.py](../tests/test_research.py)。

## 核对真实运行

[自主实验记录](../docs/autonomous-runs.md)包含新版本的程序、分数与选择过程。旧固定流程的 [MAT_05](../docs/examples/MAT_05/) 和 [ENV_05](../docs/examples/ENV_05/) 保存公开示例。对照 decisions.json 最后选中的键、task.v1.json 的 tool 和 validation.v1.json 实际使用的工具。run.json 提供配置差异、耗时和调用次数。完整私有包还包含逐条结果、报告和日志。用任务原生函数核分的方式见[中期交付记录](../docs/midterm-plan.md)。
