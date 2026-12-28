# RSI4S 科研工作台

说出要研究的问题，工作台会读取对应数据，提出分析问题，编写并执行 Python。Task Agent 负责写程序，Meta Agent 读取验证误差、残差和异常信息，决定怎样修改或何时停止。结果页能逐步查看每次尝试，下载代码、预测表和研究报告。

[自主编程演示与运行记录](docs/autonomous-runs.md) · [启动与接入说明](research/README.md) · [中期交付计划与结果](docs/midterm-plan.md) · [材料专属工作台](STUDIO.md) · [参与项目](CONTRIBUTING.md)

![工作台统一入口和两个任务示例](docs/research-console.png)

## 可以直接提交的问题

| 研究问题 | 任务与交付 |
|---|---|
| 只改三层颗粒最外层的 Er，最多调整 10 个百分点，怎样提高 300–450 波段的发光强度？ | **MAT_05**　预测表、实验代码、推荐配方和候选对比页 |
| 根据充电后的电压弛豫曲线估计放电容量，比较不同化学体系在新电芯上的误差。 | **ENV_05**　逐条容量估计、电芯分组、分体系误差和原生预测矩阵 |

两项任务都来自 [RSI4S-Bench](https://github.com/PKU-YuanGroup/RSI4S/blob/8f188e47649a964e48041545dc395f7d20f5622e/docs/task_48.md)。这版使用预先接入的公开 D0 数据。用户可以用自然语言修改支持的目标与约束。接入新的科研问题需要提供相应的数据、工具和评分接口。

## 自主编程实测

同一工作台、同一 Qwen3-1.7B 模型。每个任务都有 3 个不同的生成程序完成开发验证。两项任务都选中 v1。保留了原有的固定流程，可在网页中切换。

| 任务与指标 ↓ | 基准 → 交付，内部留出 | 原固定流程，内部留出 | 本次耗时 | 模型调用 |
|---|---:|---:|---:|---:|
| [颗粒发光，MSE × 1000](docs/examples/autonomous-MAT_05.json) | 113.21 → 90.82 | 74.09 | 49.3 秒 | 14 |
| [电芯等权 MAE，Ah](docs/examples/autonomous-ENV_05.json) | 0.06019 → 0.03214 | 0.03032 | 41.1 秒 | 9 |

两次运行都比各自起点好，原固定流程的误差更低。对照使用相同 D0 内部划分，模型与计算量有差异。未使用官方隐藏测试。要观察如何跳出原来的工具清单，可以试试下面的请求。

> ENV_05 用充电弛豫曲线预测放电容量。请先做标准化，再用 KNeighborsRegressor 测试距离加权的近邻回归，然后根据结果调整实验。

[查看实际生成的程序与失败记录](docs/examples/autonomous-ENV_05-knn.json) · [查看页面上的实验记录](docs/research-notebook.png)

## 快速启动

在仓库根目录和独立 Python 3.12 环境下执行。电池任务首次准备会下载约 1.7 GB，完成后可复用缓存。

```bash
python -m pip install -r requirements.txt
python public_data.py
python -m research.prepare_data
python -m research.web
```

打开终端打印的临时网址。无模型环境时可按编号运行规则示例。自主编程需要 [Qwen 独立环境和 Linux 沙箱](research/README.md)，请先按文档测试隔离环境。原光谱工坊保留在页面右上角，[早期实验](EXPERIMENTS.md)和[旧研究计划](docs/midterm-archive.md)已归档。

本仓库发布框架代码、示例配置和汇总记录。课程附件、原始数据、私有运行包和模型权重沿用来源许可，单独保管。
