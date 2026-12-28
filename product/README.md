# 光谱工坊 · 运行说明

## 已经拿到离线工作台

直接用桌面浏览器打开 `MAT_05.html`。页面包含本次训练的回归器和运行记录。断网后仍可以修改半径和掺杂比例、计算新配方、筛选、比较和导出。换波段或重新训练需启动在线服务。

- **配方试算**　从里到外填写外半径，按百分比填写 Yb、Nd、Er。三者之和每层不超过 100%。选择「筛选配方」，在不改变半径的前提下，每次只改变一层的一种元素，步长为 1 个百分点。选「试用」即可将原配方保存为 A，并比较两者的预测。
- **智能实验**　查看每轮训练的出发点、尝试内容、三折验证误差和保留决定。
- **预测与交付**　查看 100 条内部留出预测和误差分布，下载预测表、可重新训练的 Python 文件和 Markdown 报告。自定义配方可在试算页单独导出 JSON。

## 从源码运行

在独立的 Linux 环境中，从仓库根目录执行。测试环境为 Python 3.12。首次运行从任务发布方获取公开数据库，也可事先将对应版本的 `samples.sqlite` 放在 `.local/` 下。读取范围为公开 D0。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python public_data.py
.venv/bin/python -m product.web --port 8765
```

打开终端打印的完整临时网址。服务只监听回环地址。使用远程主机时，先建立 SSH 隧道 `ssh -N -L 127.0.0.1:8765:127.0.0.1:8765 HOST`，再从浏览器打开上述网址。启动后选择波段、规划方式和预算，点击「启动任务」。训练结束后先保存离线工作台，再启动新任务。会话只保留最近一次结果。

### 启用 Qwen 规划

默认残差策略不需要 GPU。要让 Qwen 选择实验，另备课程专用的 Python 解释器和从 [Qwen 官方仓库](https://modelscope.cn/models/Qwen/Qwen3-1.7B) 下载的完整本地权重。实测使用 PyTorch 2.9.1 和 Transformers 4.57.3。指定该环境和模型后重启服务。

```bash
export MAT_PLANNER_PYTHON=/path/to/planner/bin/python
export MAT_PLANNER_MODEL=/path/to/Qwen3-1.7B
.venv/bin/python -m product.web --port 8765
```

模型在服务器本地读取。当前每次任务有一次由语言模型做出的选择。它接收验证轨迹、波段和两个候选与剩余误差的相关性，比较两个合法选项的下一个词元分数。三版预算只追加这一次实验。四版预算会从当时的最优方案再试剩余候选。模型能影响尝试顺序和组合，选模由实测验证误差决定。

### 批量运行与核对交付件

```bash
.venv/bin/python -m product.engine --mode signal --band 300 450 --rounds 2 --output .local/delivery
.venv/bin/python -m product.verify .local/delivery
node product/check_browser.cjs .local/delivery
```

将 `--mode signal` 换成 `--mode qwen` 即可使用已配置的规划器。`--rounds` 是两版起始模型之后的追加次数。支持 250 到 1000 范围内的整数上下界，宽度至少 25。只有 300–450 对应本项目采用的 MAT_05 原题。

`solution.py` 包含 `fit(task, records)` 和 `predict(model, records)`。它保留选定的特征、波段和集成权重，重新调用时需要带标签的训练记录。HTML 则直接使用该次训练的树。验证命令先复训并核对 100 条输出，再用 105 个合成配方检查前端数值。Node 只用于这项检查。

## 数值怎么看

目标为 `log10(100 + I)`，其中 I 是所选开区间内的光谱强度总和，波长取绝对值。按层数分层，使用与 Starter Kit 对应的 seed 0 划分。基准为 T00，第二版加入元素总量与同层共掺。其后从现有最优方案追加邻层界面或径向分布。每个非基准候选在三折验证预测上搜索三种树模型的混合权重。选好方案后，用全部 457 条重新训练并检查 100 条内部留出。

新配方没有已测的实际掺杂浓度，界面以用户输入比例同时近似标称和实际浓度，能级顺序采用 `[2,24,34]`。公开样本覆盖 1–4 层，第五层属于外推。配方排序只表示模型预测的高低。筛选结果需要进一步模拟或实测。
