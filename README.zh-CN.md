# GapCrit 代码与实验结果

[English](README.md) · [论文实验索引](EXPERIMENTS.md) · [运行指南](docs/reproduction.md) · [数据说明](docs/data.md) · [提示词](docs/prompts.md)

GapCrit 训练代码审查模型，让它提供能帮助固定代码生成模型修复程序的反馈。离线采集时，先由本地审查模型尝试指导修复，再将困难样本交给教师模型。不同反馈条件下的程序执行结果决定监督样本的训练权重。

## GPU 全量训练与评估

下面的 CPU 命令只核验仓库中已保存的结果表与记录是否一致，不会训练模型，也不会发起新的评估调用。

重新运行训练和评估矩阵需要 Linux 与 CUDA、分开的训练和推理环境、本地 Qwen2.5-Coder-7B-Instruct 和 DeepSeek-Coder-6.7B-Instruct 模型快照，以及单独提供的 `gapcrit-inputs.zip`。推理加载器要求至少 24,000 MiB 空闲显存。请先阅读[完整复现指南](docs/reproduction.md)中的固定依赖、模型路径和安全说明，再运行模型生成的代码。

从仓库以外取得输入包，并按指南安装输入包、设置模型路径和 Python 解释器后，先检查计划，再运行完整矩阵：

```bash
python3 -B scripts/assets.py install /path/to/gapcrit-inputs.zip
python3 -B scripts/matrix.py plan --work work/full
python3 -B scripts/matrix.py run --work work/full \
  --train-python "$TRAIN_PYTHON" --inference-python "$INFERENCE_PYTHON"
```

该流程包含 36 个训练阶段、一次 44 例 DeepSeek 提示词试验和 110 组评估，使用历史冻结输入重新训练并评估。它不会重新采集原始训练数据。模型快照和输入归档不包含在本仓库中，归档大小与校验和见[资源清单](config/assets.json)。

## 在 CPU 上核验已存结果

此步骤用于检查结果文件和分析代码的一致性，不能代替 GPU 实验重跑。进入仓库根目录，建议使用 Python 3.11 和独立虚拟环境。

```bash
python3 -m pip install -r requirements.txt
python3 -B reproduce.py --check
```

安装依赖后可以离线运行。脚本核验数据摘要、抽样划分和实验清单，在临时目录复算 42 份 CSV，并对照[独立记录](tests/reference.csv)核验 390 项样本数和严格得分。不需要 GPU、模型、密钥或额外压缩包，也不会执行模型生成的代码。请保留 Python 断言。

- 运行 `python3 -B reproduce.py`，将新结果写到 `work/results/`。
- 运行 `python3 -B scripts/matrix.py plan`，查看 36 个训练阶段、一次 DeepSeek 提示词检查和 110 组评估的命令。
- 按表号或图号查阅[实验索引](EXPERIMENTS.md)。按数据集、方法和种子查阅[运行清单](config/experiments.csv)，其中 `artifacts/` 下的路径对应单独提供的文本数据包。

## 结果入口

[主结果与置信区间](results/rq1/main.csv) · [逐配置得分](results/scores.csv) · [消融实验](results/rq2/seed0.csv) · [六个基线](results/rq3/comparison.csv) · [首次修复](results/rq4/comparison.csv) · [离线成本](results/rq3/offline.csv) · [开发集](results/appendix/dev125.csv) · [迁移实验](results/appendix/transfer.csv)

每题采样五次，主方法按三个训练种子取均值。得分单位为百分数，差值为百分点。正文 W0 对应开发阶段的 W6，开发记录保留当时的编号。请参阅[编号与统计口径](EXPERIMENTS.md)和[历史数据限制](docs/data.md)。

## 完整回放与重新训练

若已取得两个独立数据包，可按以下步骤核验3,000 条采集记录、训练样本、分词计数和全部 170,890 条评估轨迹。请用实际路径替换示例路径。

```bash
python3 -m pip install -r requirements/replay.txt
python3 -B scripts/assets.py install /path/to/gapcrit-inputs.zip /path/to/gapcrit-traces.zip
python3 -B reproduce.py --check --verify-inputs --from-traces
```

重新训练和评估需要输入包、本地模型快照及独立的训练和推理环境。重新评估、采集和 GRPO 训练会执行模型生成的代码，应使用受限的隔离环境。调用教师模型还可能产生费用。详见[运行指南](docs/reproduction.md)。

[引用信息](CITATION.cff)沿用匿名稿署名。原创代码许可证待定，第三方材料见[来源与许可说明](THIRD_PARTY.md)。
