# 复现 MAT_05 实验

**[复现两个角色均由大模型驱动的预实验](../experiments/starter/README.md)**。本页保留首版规则流程和只替换 Meta 的可选接口。

从[仓库首页](../README.md)的步骤克隆后，在仓库根目录执行命令。若只想查看首版结果，可直接打开下载后的 `results/report.html`。

## 运行

以 Python 3.12 新建环境。Windows PowerShell 在本目录运行以下命令。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe demo.py --seeds 0 --out runs/quick
```

Linux 运行全部划分及单步补充分析。每次实验使用新目录，避免覆盖旧结果。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python demo.py --seeds 0 1 2 --out runs/main
python first_step.py runs/main
python compare.py runs/main --out runs/combined
```

脚本首次运行会取 [ModelScope 上的 MAT_05 单卷](https://modelscope.cn/datasets/purshow/RSI4S-Bench/files)，约 17.2 MB。已下载相同版本时，可提前放在 `.local/MAT_05.tar.gz.part0000`，或者把官方解包的 `packages/MAT_05/problem/data/samples.sqlite` 复制到 `.local/samples.sqlite`。版本以 `public_data.py` 记录的哈希为准。只用 `python public_data.py` 即可核对初始记录数。

## 可选的大模型接口

可选模式让大模型基于训练集汇总信息选择下一步。当前 Task 执行预定义的特征计算、拟合和预测，Meta 仅可修改特征配置。运行环境不执行模型返回的代码。若希望两个角色均由大模型控制，可进一步扩展 Task 的假设生成和诊断工具调用。

服务器若能使用 vLLM，可先参考 [Qwen3-Coder 模型卡](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)部署。以下是两卡同机试跑配置，具体卡数、上下文和模型路径由组内按显存调整。在有权使用模型权重和推理资源的服务器上运行。先确认本机已有权重或允许下载。

```bash
# 单独的推理服务环境
vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct --host 127.0.0.1 --port 8000 --tensor-parallel-size 2 --max-model-len 8192
```

同一主机另开终端，在项目的 Python 环境里执行以下命令。也可使用现有的兼容服务，将 `--llm` 改为服务实际返回的模型名。

```bash
export RSI_BASE_URL=http://127.0.0.1:8000/v1
python demo.py --llm Qwen/Qwen3-Coder-30B-A3B-Instruct --seeds 0 --out runs/llm-smoke
```

只接受本机 HTTP 或远端 HTTPS。需要认证时通过运行环境注入 `RSI_API_KEY`。使用外部服务前核对数据许可和计费，接口会收到任务简述、折外汇总及上轮决策。一次完整运行每个种子调用 Meta 两次，每次最多生成 1024 tokens，超时 90 秒，不重试。输出不是合规 JSON 时会中止并保留已有记录。适配器只做过模拟响应测试，尚未连接真实模型端点验证。

## 如何读结果

- `public_data.py` 按核心加壳层的区域数分层。主实验沿用 Starter Kit 的种子 0 分法，另用种子 1、2 检查结果对划分的敏感性。各次均取 457 条训练和 100 条内部留出，Q 新标签为 0。各划分内部样本、组别无交叉，不同划分之间有重叠。
- `model.py` 的空策略沿用课程包 T00 三个树回归器及原权重。新增的四个候选组各有六个特征。元素总量使用浓度乘区域体积的总和与最大值，同层共掺使用元素对浓度乘积按体积加权，邻层界面计算相邻区域跨元素的乘积并按半径平方加权，径向分布统计体积加权的相对位置和离散程度。这些是用于验证的表征假设。
- 目标为 `log10(100 + I)`，其中 I 为满足 `300 < |x| < 450` 的光谱 y 值之和。模型预测仅使用结构，按 MSE × 1000 计分，越低越好。
- `demo.py` 调用 Task 在 457 条上做三折交叉验证。每条样本的预测来自没用该条数据拟合的模型。Meta 看到折外误差和未用特征与折外残差之间的最大绝对 Spearman 相关。规则版选择相关最高的组。预设版始终先加元素总量，再加同层共掺。两条路径都执行两次修改，按最后一版评分，不根据外层成绩回选。
- 主实验用相同模型、划分、候选库、逻辑评估次数。起始折外预测共享缓存，实际耗时不宜直接对比。第一步补测是在发现两条路径可能殊途同归后增加的探索性分析，单独保存。配置中记录了特征顺序，顺序会影响随机抽样的树模型。后续更严谨的实验可固定特征列顺序。
- `runs/<实验>/seed-*/` 下 `fixed` 与 `adaptive` 分别保存每轮配置、修改差异、动作理由、耗时和调用量。`split.json` 记录留出集合摘要，`frozen.json` 记录冻结策略，`predictions.jsonl` 保存反馈组预测。可分享的 `results/` 只保留汇总、对照表和配置证据，排除原始数据和样本标识。

## 来源与边界

本次结果可在 `results/evidence/seed-0/adaptive/` 逐轮复核。种子 0 的本地 T00 得分为 113.21，课程包示例参考约 112.88，原因尚未定位。本文采用本地配对实测值。种子 1 第一次运行在策略冻结后、输出留出结果前中断，原配置重跑得到相同折外分与动作。三个成功划分主实验合计约 464.5 秒，补测 66.3 秒，按各进程耗时累加，不含中断、安装和下载时间。种子 0 来自首轮运行，种子 1、2 在独立目录完成。合并时核对了主程序哈希、依赖、划分和每轮配置。

参考 [RSI4S-Bench](https://github.com/PKU-YuanGroup/RSI4S)、[MAT_05 说明](https://github.com/PKU-YuanGroup/RSI4S/tree/main/tasks/naturebench-active/MAT_05/problem)、[SUNSET 原研究](https://doi.org/10.1038/s43588-025-00917-3) 和[数据出处](https://doi.org/10.6084/m9.figshare.25130921)。`model.py` 改编自课程 Starter Kit 的 `example/T00.py`，沿用 [MIT 声明](../LICENSE-Starter-Kit.txt)。未打包上游 HyperAgents 的受限文件或数据。使用上游套件时请另行遵循原许可。

本实验是轻量本地实现。使用公开训练池内部分割、独立实现的同名指标，未运行上游完整沙箱、官方四小时协议或独立 IID/OOD 测试。课程包的 `check` 对应历史示例，`run` 会调用付费 API。不要用本页结果宣称官方排名。
