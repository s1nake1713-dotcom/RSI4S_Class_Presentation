# 如何把自己的工作加入项目

选择一个自己感兴趣的使用场景。欢迎改进在线训练、配方筛选、结果导出或演示体验，也欢迎记录试用时遇到的问题。已有类似尝试时，可以在对方的 Issue 或草稿 PR 下讨论，也可以独立实现后对照。

## 开始一个改动

有写权限时，克隆主仓库。如果没有写权限，在 GitHub 点 **Fork**，克隆自己的副本，再把 PR 的目标选为 `s1nake1713-dotcom/RSI4S_Class_Presentation:main`。

```bash
git switch main
git pull --ff-only
git switch -c experiment/overlap-first
```

示例分支名可以换成自己的方向，例如 `feature/task-tools` 或 `docs/demo`。如果要改同一个入口文件，可以提前发 Draft PR 让别人看到进展。开 Issue 完全自愿。

## 文件放哪里

| 贡献 | 建议位置 |
|---|---|
| 工作台、模型交付、配方筛选 | `product/` 和 `tests/test_product.py`，附试用步骤 |
| 独立方法、新任务、对照实验 | `experiments/<简短名称>/`，附运行方法和结果摘要 |
| 现有 Task、Meta、评测或工具改进 | 对应的 Python 模块和 `tests/` |
| 复核、图表、演示脚本 | `docs/` 或相应实验目录 |
| 大文件、原始输出、模型权重和运行日志 | 本地 `.local/` 或 `runs/`，两者都已忽略 |

`results/` 保存首版实验快照。新实验建议另存摘要，保留原始对照。不同实验可使用独立环境和依赖文件，不必修改公共环境。

## 提交和验证

在已安装依赖的环境中，代码改动可以先执行 `python -m unittest discover -s tests -v`。涉及 Python 文件和依赖的 PR 配有 GitHub Actions，测试使用模拟模型响应，无需下载任务数据或配置 API 密钥。

以下示例假设新实验放在 `experiments/overlap_first/`。提交前将路径换成本次改动，检查暂存内容，尤其是实验日志和截图。

```bash
git status --short
git add experiments/overlap_first/
git diff --cached --stat
git diff --cached
git commit -m "Compare a fixed overlap-first policy with residual feedback"
git push -u origin HEAD
```

在 GitHub 打开 **Compare & pull request**。写清楚改动、验证方法和局限，选择主仓库的 `main`。需要其他人接手时，也可以直接在 PR 里留下未完成的部分。

## 实验怎么比较

同一对照尽量保持数据划分、模型、标签预算和计算预算一致。把额外调用和失败记录一并写清楚。区分内部验证、事后补测和独立测试，保留没有提升的结果。

公开前检查截图、Notebook 输出、模型回复和配置。删除访问令牌、真实样本标识、个人路径和内网地址。若复用外部代码或数据，请保留出处和适用的许可。
