# RSI4S Class Presentation

科研 Agent 每多做一次实验，能从上次的错误中学到什么？我们先用 [RSI4S-Bench](https://github.com/PKU-YuanGroup/RSI4S) 的 **MAT_05 上转换纳米颗粒发光强度预测**做一次可复现的对照。欢迎添加新的任务、策略、分析工具或展示材料。

**[1 月 6 日中期答辩计划](docs/midterm-plan.md)**　查看项目来源、真实实验、演示方法和进度。可以按兴趣选择任一方向参与。

[参与项目](CONTRIBUTING.md) · [复现实验](docs/reproduction.md) · [研究问题](docs/research.md) · [三框架配对结果](experiments/verified/paired.csv) · [讨论区](https://github.com/s1nake1713-dotcom/RSI4S_Class_Presentation/issues)

## 隐藏旧实测以后，Agent 会给不同候选不同的预期吗？

[四种历史信息消融](experiments/exposure/README.md) · [逐例交互回放](experiments/exposure/demo.html) · [240 项预报](experiments/exposure/forecasts.csv) · [360 条实验路径](experiments/exposure/paths.csv)

只给方向、只给假设或不给历史，模型都不再整套复用归档实验的 11 个数字。但在这三组的 **180 项预报中，模型把全局误差变化一律填成了 −1.2**。它还预报所有候选都会因 MAE 增量过大被拒，实测没有一项触发这条规则。

在 9 条旧错误上，假设记忆让模型在两项都合格时 14/14 次选中验证误差较低的方案。只有一项合格时，它只选对 2/4，完整历史是 3/4。打开回放，对照 E01 和 E03，就能看到“能给合格方案排序”和“能预先排除失败实验”的差别。

## 分开预测以后，Agent 能分辨两个新实验吗？

[预测与排序消融报告](experiments/ranking/README.md) · [交互回放](experiments/ranking/demo.html) · [逐项预报](experiments/ranking/forecasts.csv) · [180 条路径](experiments/ranking/paths.csv)

交换两个候选的位置后，模型对同一特征的数值预报完全稳定。继续追查却发现，**120 项新预报中的 11 个数字，逐项都与归档实验的实测值相同。** 即便分开调用、每次只给一个候选，它对不同的材料特征仍报出同一套数字。

9 条旧错误正反各一次，LLM 排序下，联合与独立预测都选中 16/18 个合格实验。按登记预报选能达到 18/18，但 18 次全部依靠固定特征顺序破平局。只把这个顺序倒过来，事后复算就只剩 14/18。回放里可从 E01 的预报对照表追到最后的实验选择。

## 把两个候选换个位置，Agent 还会做同一个实验吗？

[正反序与证据引用实验](experiments/grounding/README.md) · [交互回放](experiments/grounding/demo.html) · [15 条配对记录](experiments/grounding/paired.csv) · [逐项预测](experiments/grounding/forecasts.csv)

上轮 9 次选择全部通过验收，但固定选第二项也能做到。这次把同一对材料特征正反各摆一次，常规修订和要求引用实测与阈值各跑一遍。**在 9 条旧错误中，两组都只有 1 条换序后还选同一个特征。** 其余 8 条都跟着第二个位置走。

要求引用后，选中合格项仍是 16/18，选中验证误差较低项从 10/18 变成 8/18。差别全部来自 E14。该例的最终留出误差更低，但引用时写反了改善量的符号，常规组跨次复跑也改过选择。先看 E01 的四个正确数字怎样导向错误判断，再用 E14 检查一次留出改善能支持多强的结论。

## 把错在哪里直接告诉 Agent，下一次实验会选得更好吗？

[强制纠错的四组实验](experiments/correction/README.md) · [按案例交互回放](experiments/correction/demo.html) · [15 个案例配对表](experiments/correction/paired.csv) · [逐步预报](experiments/correction/forecasts.csv)

我们将上一轮的 9 条真实错误和 6 条正确预测固定下来，分别开关数值一致性检查和 Verifier 直接裁决。60 条真实闭环中，所有组都能提交自洽的数值。回到 9 条错误记录，四组只在同一条记录上正确重述了全部事实，修订文字仍把测量结果解释反了。

四组最后都选中了 9 个合格候选，固定选菜单第二项也能做到。直接裁决只在 **E14** 改变了选择。这个案例里，两项都合格，改选后验证误差高 4.320，留出误差低 7.336。回放可逐步检查这一例如何影响整组均值。

## 让 Agent 预报具体数字，再给它看偏差，它会改判吗？

[数值预测和独立核验的四组消融](experiments/calibration/README.md) · [六步离线回放](experiments/calibration/demo.html) · [逐项预测和偏差](experiments/calibration/forecasts.csv) · [按划分比较](experiments/calibration/paired.csv)

32 号划分里，Agent 预测新增界面特征会让两层颗粒组误差上升 42.91%，七次都变差。实验只上升 0.58%，三次变差。独立 Verifier 把差距算出来交给它，Agent 却仍把预测评为“全对”。

我们分别开关数值预测和核验反馈，运行了 40 条真实闭环。数值组更常猜对拒绝，却漏掉了更多能通过的实验。开启核验后，两个数值组的实际提案和最终选模在十个划分上完全相同，均只找回四个机会中的一个。分类组多找回两个，但其中一次在收到反馈前就已改选。**目前没有证据表明模型能稳定利用偏差修正假设。**

## 复试前先判断失败条件变没变，能选得更准吗？

[三组结果与案例](experiments/forecast/README.md) · [六步离线回放](experiments/forecast/demo.html) · [逐项预测与修正](experiments/forecast/forecasts.csv) · [按划分比较](experiments/forecast/paired.csv)

换了发光波段，过去没用的特征可能重新有用。我们让 Meta 在 Task 选实验前先预测旧拒绝条件是否仍在，做完实验再对照结果修正假设。三组重新跑完 30 条完整路径，**直接允许复试、先预测再修正、随机选第二项都找回了 4 个有效机会中的 2 个**。预测组和随机组同为 7 次复试通过 2 次，直接组为 9 次通过 2 次。

值得追查的是模型怎样判断变化。真正消失的 5 个旧条件，它只认出 1 个。7 次实际复试里，6 次至少判错一项，事后只认出了 2 次。看回放的 35 号可核对条件如何改变，32 号可追踪一次纠错和一次误判。

## 记准失败原因后，Agent 能找回值得重做的实验吗？

[核验与复试的四组消融](experiments/retest/README.md) · [六步离线回放](experiments/retest/demo.html) · [逐条核对记忆](experiments/retest/recall.csv) · [逐划分结果](experiments/retest/paired.csv)

上一轮被保留的三次成功复试都是规则自动选的。这次固定项避开旧失败，复试只能由 Task 自己提出。我们分别开关事实核验与复试权限，重新运行 40 条完整路径。

核验后，Meta 在 20 条旧记录中答错的拒绝原因从 **9 条降到 2 条**。新波段有 4 条旧失败能通过，允许复试时，读原文的 Agent 找到 3 条、保留 2 条，读核验版的 Agent 找到 2 条、保留 1 条。核验提高了原因复述的准确度，仍没有证据说明它更会挑选复试机会。回放中的 35 和 39 号展示了复试通过后，留出误差向相反方向变化的两个例子。

## 换一个波段，记住旧失败能少走弯路吗？

[结果和方法](experiments/memory/README.md) · [下载后离线回放](experiments/memory/demo.html) · [逐项验收](experiments/memory/attempts.csv) · [配对结果](experiments/memory/paired.csv)

让 Meta 自己总结旧波段被拒的实验，再用相同预算预测邻近波段的发光强度。每组 40 项候选中，无记忆被拒 **15** 项，直接给历史表 **10** 项，只给总结 **9** 项，纯规则 **9** 项。七次在基础模型上直接加相邻层交互的失败，带历史的两组都避开了。

**少被拒不保证最后预测更准。** 无记忆组的平均内部留出误差为 57.318，历史表和总结组均为 58.351，纯规则为 58.370。打开 30 号的第二轮，无记忆组试了元素总量并通过，两组带记忆的智能体都试了相邻层交互，未能通过，只能退回父模型。四组都用满预算，没有节省拟合次数。

## Meta 能纠正自己的判断，并让 Task 改变实验吗？

[三批对照与复现](experiments/feedback/README.md) · [反转预测](experiments/feedback/demo.html) · [复核初稿](experiments/feedback/revision/demo.html) · [检验建议](experiments/feedback/action/demo.html)

在 MAT_05 的新开发划分 30–39 上，Task 先登记一项特征能否降低验证误差。我们保留真实分数，只把预测反过来再问一次。原始 Meta 对 20 道题全部回答“反驳”。

追加实验让 Meta 看到同一份初稿和实测方向。普通重审有 5/10 个划分正反两题都答对，要求先分别写出“当时预测什么”和“实际发生什么”后达到 **8/10**。两种重审的下一轮指令却逐字相同。进一步让 Meta 从可做的实验中点名建议一项，Task 改选了 **6/10** 次，最终配置改变 **0/10** 次。三次实验分别检验了判断、行动和最终收益。

**现场演示**　下载第二个回放文件，选择划分 30。观察模型如何把误差从 112.61 到 110.22 误读成上升，又如何在逐项复核中纠正。打开第三个回放，查看替换建议后哪些实验真的发生了变化。各批独立生成，全部页面可单独离线打开。

## 每轮只能试两项，怎样让智能体用好这两个名额？

**[下载后离线逐步演示](experiments/hybrid/planned/demo.html)** · [主实验回放](experiments/hybrid/demo.html) · [两批完整结果与复现](experiments/hybrid/README.md) · [每个候选的去向](experiments/hybrid/exploration.csv)

模型曾因特征排在最后而漏掉同层共掺。我们给训练残差信号最强的一项保留实验机会，另一个名额由 Task 看乱序菜单自主提出。两个方案分别验证，Meta 在合格项里选择、写下下一轮指令，Task 带着真实检查结果再做一轮。所有决定封存后才评留出误差。

| 十个划分的平均留出 MSE × 1000 ↓ | 随机两项 | 最强项＋随机 | 纯 LLM | 纯规则 | 最强项＋LLM，Meta 评议 |
|---|---:|---:|---:|---:|---:|
| 主实验 | 70.56 | 68.89 | 68.71 | 62.96 | 62.87 |
| 初始计划改为两条假设和一条指令 | 70.56 | 68.89 | 66.54 | 62.96 | 62.54 |

**完整混合闭环能减少遗漏。探索的额外收益还不稳定。** 主实验对纯规则一胜八平一负。单独看第二项、固定规则选模时，混合提案为 64.53，八平两负。检查原话还发现 Meta 十次都照抄初始计划的字段说明。我们改了工具结构重跑，混合路线首轮六次改变提案，最终只改了一次提交。两批每条路径都用 110 次等效拟合，推理消耗分开列出。

打开上方演示文件，选划分 **25** 的 HM，点“逐步演示”。先看为什么单独加共掺被拒，再看它怎样和总量一起通过。切换 SM 对比漏掉共掺的后果。主实验的 **27 和 28** 可复核同一探索思路的一负一胜。页面回放已保存的真实调用，无需现场联网或运行大模型。

## 去掉字母代号后，智能体会提出更好的实验吗？

**在上一轮呈现方式实验中，残差规则的最终误差更低。** 在相同十个划分、每条轨迹 110 次等效拟合下，规则得到 62.96。独立打乱候选行序和字母映射后，Qwen3-8B 得到 64.53。去掉代号、按随机行序直接填特征名得到 68.85。这里报告内部留出 MSE × 1000，越低越好。换用 Meta 选模没有改变最终提交。

补充实验把两种影响分开了。首轮只换行序，十次有六次改选。只换特征对应的字母，十次有三次改选。直接写特征名后只换行序，仍有六次改选。划分 25 里，同一份证据下把共掺从首行移到末行，Task 就漏掉了残差信号最强的特征，最终误差从 70.72 升到 106.46。

[完整对照与划分 25](experiments/position/README.md) · [提案与代号](experiments/position/proposals.csv) · [逐划分结果](experiments/position/paired.csv) · [运行证据](experiments/position/evidence/trial.json)

## 前一轮的提案与选模消融

我们参考 [RSI4S-Bench 的固定程序对照](https://arxiv.org/html/2612.10785v3#S5.SS1)，固定 Task 和 Meta 程序，让它们按实验结果调整材料预测方案。在十个新划分中，规则和 Qwen3-8B 各提两个实验，分别交给最低验证误差规则、Meta 和 Task 自检评选。统一验收和每条路径 110 次等效拟合。表内为内部留出 MSE × 1000，越低越好。

| 提案方式 | 规则选模 | Meta 选模 | Task 自检 |
|---|---:|---:|---:|
| 残差规则 | 62.96 | 62.96 | 62.96 |
| LLM | 64.35 | 64.35 | 64.35 |

**选模有 15 次真实选择，三种方法全部选得一样。** 替换提案后九平一负。唯一差距来自划分 21，LLM 提出的界面方案验证时领先，留出时却落后 13.89。把候选与代号的映射倒过来再问 20 次，模型仍有 19 次填写 AB，20 次的实际提案集合全部改变。这个现象促成了上面的独立随机化实验。

[完整消融与误差分解](experiments/ablation/README.md) · [逐划分结果](experiments/ablation/paired.csv) · [29 次去重决策](experiments/ablation/decisions.csv) · [顺序检查](experiments/ablation/evidence/order.json)

## 前一轮，更严格的验收能选到更好的模型吗？

12 月 28 日，我们把 [Cell-RSI 的决策机制](https://arxiv.org/html/2612.32220v1#S3.SS2)移到 MAT_05，用同一 Qwen3-8B 实跑三种流程和一组无 LLM 对照。两轮共 30 条 LLM 闭环、180 次生成。每行是五个划分的内部留出平均 MSE × 1000，越低越好。

| 预测器 | 原框架 | Cell-RSI 适配 | 改进版 | 同验证器规则 | 固定总量和共掺 |
|---|---:|---:|---:|---:|---:|
| 原始输出 | 73.97 | 108.52 | 108.52 | 108.52 | 67.41 |
| 统一下界后全部重跑 | 72.33 | 69.59 | 67.40 | 67.40 | 67.40 |

第一轮的候选经常因为预测低于物理下界被拒，回退的初始模型却也五次越界。我们在计算任何留出分前给所有组统一施加下界。第二轮改进版相对 Cell-RSI 一胜四平，**五次都只给 Meta 留了一个合法答案**。规则组最后也选了相同的特征。训练开销不同，当前结果无法证明 LLM 优于规则。

[复现方法、成本与反例](experiments/verified/README.md) · [逐次配对表](experiments/verified/paired.csv) · [真实决策](experiments/verified/evidence) · [中期计划](docs/midterm-plan.md)

## 先导实验怎样改变下一次实验的方向？

我们复用了课程 MAT_05 Starter Kit 的 Task、Meta 入口和工具协议，两个角色都由 Qwen3-8B 驱动。原始预测器已知道各层半径和元素浓度。接下来只允许改两次，它们会优先研究哪些结构信息？

只给总分时，三次都先看元素靠近中心还是表面，再试相邻层的交互。给 Meta 多看一项信息，告诉它哪些结构描述与预测偏差有关，三次都改为先看哪些元素掺在同一层。

| 三个开发划分的平均误差 ↓ | 只看总分 | 给 Meta 增加残差诊断 |
|---|---:|---:|
| 初始 T00 | 109.69 | 109.69 |
| 两次修改后 T02 | 106.06 | 75.88 |
| 选模后实际提交到内部评估的版本 | 108.64 | 75.88 |

同样的特征库下，固定共掺与总量得到 72.20，直接选与残差相关性最高的特征得到 73.25。当前更有针对性的反馈改善了这套流程的预测成绩，尚未显示大模型优于简单规则。所有结果限于内部验证。

[真实双 Agent 预实验与复跑命令](experiments/starter/README.md) · [六条轨迹与逐轮分数](experiments/starter/paired.csv) · [固定、规则与穷举对照](experiments/feature_controls/README.md) · [开放认领](https://github.com/s1nake1713-dotcom/RSI4S_Class_Presentation/issues)

## 首版规则演示（无大模型）

Task 根据纳米颗粒的结构训练回归器。Meta 观察训练集的折外误差，选取下一组特征。程序写出新配置，下一轮重新读取、训练并记录结果。所有策略冻结后，才在同一份留出数据上比较。

| 修改次数 | 预设顺序 ↓ | 规则 Meta ↓ | 观察 |
|---|---:|---:|---|
| 0 次 | 109.69 | 109.69 | 相同初始模型 |
| 1 次，事后补测 | 100.92 | 79.20 | 反馈组先选同层共掺，误差低 21.52% |
| 2 次，主实验 | 72.20 | 73.75 | 预设组也加入共掺，反馈组误差高 2.14% |

以上为三个划分的平均 MSE × 1000，越低越好。每组用 457 条训练、100 条内部留出，不追加标签。三个划分之间有重叠。上表来自确定性 Task 和规则 Meta，大模型调用次数为 0，未使用官方独立测试集。

从种子 0 的 [反馈记录](results/evidence/seed-0/adaptive/trace.json) 可以跟到 [第一次修改](results/evidence/seed-0/adaptive/M00.diff) 和 [下一轮配置](results/evidence/seed-0/adaptive/T01.json)。下载仓库后，双击 [results/report.html](results/report.html) 可离线查看图表。

## 快速复现首版规则演示

双 Agent 实验另见[服务器运行说明](experiments/starter/README.md)。以下规则版需要 Python 3.12。默认走 CPU，不需要模型密钥。首次运行实验会从 ModelScope 下载约 17 MB 的 MAT_05 数据，单元测试无需下载数据。

```bash
git clone https://github.com/s1nake1713-dotcom/RSI4S_Class_Presentation.git
cd RSI4S_Class_Presentation
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python demo.py --seeds 0 --out runs/quick
```

打开 `runs/quick/report.html` 查看本次结果。再次运行时换一个输出目录。[Windows 命令、完整三组实验与可选大模型接口](docs/reproduction.md)。

## 从感兴趣的地方开始

没有固定分工。可以直接开分支或 Fork，也可以先在 [Issues](https://github.com/s1nake1713-dotcom/RSI4S_Class_Presentation/issues) 留下想法，方便一起做。

| 想研究什么 | 可以从哪里开始 |
|---|---|
| 如果一开始就用同层共掺，反馈还能带来额外收益吗？ | [特征与模型](model.py)、[实验流程](demo.py) |
| 反馈会怎样影响下一步选择？ | [双 Agent 流程](experiments/starter/run.py)、[错位检查](experiments/starter/sensitivity.py) |
| 两轮尝试里，哪次反馈改变了后续实验？ | [候选分配与评议](experiments/hybrid/design.py)、[主实验配对表](experiments/hybrid/paired.csv)、[计划修订对照](experiments/hybrid/planned/paired.csv) |
| 为什么改变候选顺序会改变提案？ | [排列设计](experiments/position/design.py)、[对照结果](experiments/position/README.md) |
| 怎么检查数据泄漏、复现性和选择偏差？ | [数据划分](public_data.py)、[结果核对](compare.py) |
| 想做其他 Bench、独立想法、可视化或答辩演示？ | [独立实验说明](experiments/README.md)、[报告生成器](report.py)、[研究脉络](docs/research.md) |

把完成的部分通过 Pull Request 合入 `main`，带上复现命令或预览即可。仓库公开，请勿提交凭据、原始数据、个人路径、逐样本预测或未获许可的附件。

## 来源

参考 [RSI4S-Bench 论文](https://arxiv.org/abs/2612.10785)、[MAT_05 任务](https://github.com/PKU-YuanGroup/RSI4S/tree/main/tasks/naturebench-active/MAT_05/problem) 与 [SUNSET 研究](https://doi.org/10.1038/s43588-025-00917-3)。`model.py` 改编自课程 Starter Kit 的 T00，保留[原始 MIT 许可](LICENSE-Starter-Kit.txt)。数据沿用来源条款，仓库不分发原始数据。
