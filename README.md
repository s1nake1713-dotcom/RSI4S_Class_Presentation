# RSI4S 科研工作台

上传 CSV 或 Excel，写下要预测的目标和希望拿到的结果。工作台会检查数据、规划步骤、编写 Python，在隔离环境里运行实验。遇到报错时，Agent 可以修改当前程序或换一种方法。最后逐项对照需求，交付研究报告、预测表、源代码和可离线查看的实验记录。

[三次网页实测与复现](docs/workflow-runs.md) · [安装与使用](research/README.md) · [中期计划](docs/midterm-plan.md) · [材料专属工作台](STUDIO.md) · [参与项目](CONTRIBUTING.md)

**[Agent 自己查接口后，能少走多少弯路？](docs/discovery-results.md)**　两场各跑三小时。虚拟细胞达标实验从 11 轮增至 39 轮，最终成绩持平。HiggsML 第 534 轮在重复提交后重新检索、改写程序并刷新公榜成绩，整场测试分仍低于上轮。两场的重复失败占比都有上升。

[下载双赛离线回放](https://github.com/s1nake1713-dotcom/RSI4S_Class_Presentation/raw/refs/heads/main/docs/discovery-demo.html) · [命令行启用自主检索与复核](docs/discovery-runbook.md) · [查看逐轮证据](docs/examples/discovery-evidence.json.gz)

**[上轮三小时双赛道重跑](docs/season-followup.md)**　HiggsML 有效提交率从 9.17% 提至 29.22%，测试成绩与固定基线基本持平。虚拟细胞的平均绝对误差下降 50.6%，综合分下降。查看追加组第 15 轮，了解为什么高分方案没有入选。

[下载正式组回放](https://github.com/s1nake1713-dotcom/RSI4S_Class_Presentation/raw/refs/heads/main/docs/season-primary.html) · [下载追加组回放](https://github.com/s1nake1713-dotcom/RSI4S_Class_Presentation/raw/refs/heads/main/docs/season-feedback.html) · [本轮运行与复核](docs/season-goals.md) · [上轮结果](docs/season-results.md)

![提交研究问题或上传表格](docs/research-console.png)

## 先试一张自己的表

在「自主编程」中选择一份带表头和目标值的脱敏表格。可以让模型识别目标，也可以在预览里选定目标列、分类或回归、需要隔离的分组列。同一对象有多次测量时，建议按对象分组。

> 根据理化指标预测葡萄酒的 cultivar 类别，比较至少两种分类器，给出准确率、宏平均 F1 和混淆矩阵。

这是一个没有单独编写适配器的例子。[制作演示用表格](docs/workflow-runs.md#准备一份可复用的样表)后，直接上传就能试。分类会输出准确率、宏平均 F1、逐类表现和混淆矩阵，回归会输出 MAE、RMSE 和 R²。新表格当前支持单目标监督学习。材料和电池问题还有专用的约束、评估与交付工具。

## 三个真实任务

使用 Qwen3-1.7B 从网页提交。开发集选模，留出集做最后检查。下表的验收数量对应系统识别并找到证据的要求。

| 需求与运行记录 | 内部留出结果 | 最终选择 | 验收 |
|---|---|---|---:|
| [上传葡萄酒理化指标表，辨别品种](docs/examples/workflow-TABLE.json) | 36/36 正确，宏平均 F1 为 1.0000 | 逻辑回归基线，与 Bagging 开发集打平 | 5/5 |
| [MAT_05 · 在最外层寻找 Er 浓度](docs/examples/workflow-MAT_05.json) | MSE × 1000 从 113.21 降到 90.75 | v3 随机森林，建议将 Er 从 0% 调至 10% | 3/3 |
| [ENV_05 · 预测新电芯放电容量](docs/examples/workflow-ENV_05.json) | 电芯等权 MAE 从 0.06019 降到 0.03164 Ah | v1 极端随机树，NCM 体系误差最高 | 2/2 |

材料与电池使用 [RSI4S-Bench](https://github.com/PKU-YuanGroup/RSI4S/blob/8f188e47649a964e48041545dc395f7d20f5622e/docs/task_48.md) 的公开 D0 内部划分。未使用官方隐藏测试。配方需要实测。新表格样本较少，新增模型没有超过基线。[之前的固定流程](docs/midterm-plan.md)在两个内置任务上误差更低。

![上传表格的需求核验与工作流证据](docs/workflow-checks.png)

## 怎样知道 Agent 做了什么

- **Planner** 根据请求和数据提出计划。工作台标记步骤来自模型、用户要求还是运行时依赖。
- **Task** 调用数据工具、查询已安装库的接口并生成分析和预测程序。小样本试跑记录实际调用。执行错误会带着报错行和参数提示返回给模型。
- **Meta** 读取开发分数、诊断和失败记录，决定继续尝试、补充分析或停止。程序按开发分数择优，保留早期更好的版本。
- **需求验收** 检查预测、算法调用、指标阈值和交付文件。未通过的要求会在报告中单列。自然语言核验有覆盖范围，复杂要求仍需对照原文查看证据。

## 快速启动

自主编程需要独立的推理环境与 Linux 沙箱，先按[运行说明](research/README.md)配置并检查。只用自带表格时可以跳过两个内置数据准备命令。

```bash
python -m pip install -r requirements.txt
python public_data.py                 # 可选，材料
python -m research.prepare_data       # 可选，电池，约 1.7 GB
python -m research.web
```

打开终端输出的临时网址。未配置模型时，可用内置任务的规则示例。原材料界面、[上一版自主编程实测](docs/autonomous-runs.md)和[早期实验](EXPERIMENTS.md)保留。

上传文件将在运行服务的计算机上解析。请只上传有权处理的脱敏数据，妥善保存包含标签、列名和预测的运行包。仓库只发布框架、测试、公开示例的运行摘要和截图。
