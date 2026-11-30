# 训练记录与重建

最终采用 `run2/epoch-1`，它从 `run1/epoch-2` 恢复训练。本目录不包含 base、tokenizer 或 adapter 权重，不包含原始课程数据集、480 原题 chat 副本、原始 train_labels、验证/测试训练样本。正式成绩复现加载已经提交的冻结资产；下列训练命令供审核和重建学习过程，整理本目录时没有重新训练。

## 已核实的训练过程

| 记录 | 实际训练样本 | 平均 loss | 该次训练进程累计秒数 |
|---|---:|---:|---:|
| run1 epoch-1 | 480 | 0.4274133692 | 106.0571 |
| run1 epoch-2 | 480 | 0.1750325018 | 225.1337 |
| run2 epoch-1 | 960 | 0.1177435289 | 205.5857 |

`records/` 中三个 epoch JSON 是原始文件的逐字复制。`seconds` 是脚本从训练循环开始计的累计时间；不能把 run1 的两行相加。run1 峰值 CUDA 分配为 12,296,966,144 字节，run2 为 12,298,719,744 字节。完整逐 batch stdout 未作为工作区文件保留，因此没有补造 batch 日志。

公开 base 为 `Qwen/Qwen3-0.6B`，课程固定 revision 为 `c1899de289a04d12100db370d81485cdf75e47ca`。七个 base/tokenizer 文件的实测大小和 SHA256 见 `public_base_manifest.json`；三个历史 adapter 的文件哈希见 `records/adapter_identity.json`，这里只保存身份信息，不附权重。

LoRA rank=16、alpha=32、dropout=0.05、bias=none，训练 q/k/v/o/gate/up/down projection 的 A/B 矩阵。冻结 base 其余参数；训练代码断言只有 lora_A/lora_B 可训练。实际可训练参数 10,092,544，base 加 adapter 的唯一参数总数 606,142,464。随机种子 31；使用 AdamW、梯度裁剪 1.0、非重入 gradient checkpointing；支持 BF16 时用 BF16，否则 FP16。总 token 上限 2700，目标 token 上限 900。目标以 EOS 结束，prompt 与 padding label 为 -100。

run1 的 batch=2、梯度累积=6、学习率=0.0002；run2 的 batch=2、梯度累积=8、学习率=0.0001。run1 的累积次数不是脚本默认的 8。上述参数已核对当时成功退出的启动命令及原始脚本默认值。

原始启动命令如下；完整可读记录也保存在 `records/historical_commands.json`：

```text
.model-env\Scripts\python.exe -X utf8 -u experiments/fit_adapter.py --base model-base --out adapters/run1 --epochs 4 --batch 2 --accum 6

.model-env\Scripts\python.exe -X utf8 -u experiments/after_checkpoint.py outputs/validation-lora-e4-score.json experiments/fit_adapter.py --base model-base --out adapters/run2 --epochs 2 --batch 2 --accum 8 --lr 0.0001 --resume-adapter adapters/run1/epoch-2 --augmentation experiments/adapter_augmentation.jsonl --augmentation-max 240 --choice-data experiments/preference_augmentation.jsonl --choice-max 240
```

`after_checkpoint.py` 仅等待此前评测进程结束；命令中的评测文件名是调度依赖，不是训练输入。run1 实际运行四轮、run2 实际运行两轮，但所选 checkpoint 只依赖 run1 前两轮和 run2 第一轮。

## 数据来源与顺序

基础 480 条只从原版课程包的 `train.jsonl`、`train_memory.jsonl` 和官方工具生成。`base_prefix_recipes.json` 保存历史调用顺序的紧凑配方：draft、hint、schema 及提示索引；不含问题、SQL、答案或结果行。`training_data.py` 用原版官方 Episode/Tools 重新执行这些调用，每题仍遵守八次预算，并逐条检查重建 prompt 的 SHA256。配方来自保留的 TRAIN 轨迹，其文件哈希也已记录。

`data/adapter_augmentation.jsonl` 是 719 条 TRAIN 金标准 SQL 的复合 AST 扰动，来自 406 道训练题。它们经过真实官方 check/schema 调用，只保留公开执行不匹配的派生任务。没有外部模型生成增强数据。run2 用独立 `random.Random(31)` 打乱，再取前 240 条。

`data/preference_augmentation.jsonl` 是 584 条派生 A/B 比较，来自 157 道训练题。两个候选都通过公开 TRAIN check，其中一个通过官方三个 TRAIN 实例，另一个没有；候选顺序成对交换。标签来自历史 `collect_train.py` 的官方 TRAIN 评分，原始标签文件 SHA 记在来源记录中。run2 用独立 `random.Random(41)` 打乱，再取前 240 条。随附的派生 chat/target 已足以重建训练，无需附原始 train_labels。

run2 拼接顺序是基础 480、增强 240、比较 240，共 960 条；原始 token 限制后仍保留 960 条。两种派生文件的 SHA256 与 run2 epoch-1 日志中的 SHA 完全一致。来源与校验记录在 `data/*.provenance.json`、`data/*.validation.json` 和 `records/data_provenance.json`。

## 从原课程包重建

在单独环境安装 `requirements-training.txt`。其中 `torch==2.7.1+cu128` 来自 PyTorch CUDA 12.8 wheel 源；训练需要可用 CUDA GPU。其余版本见 `records/environment.json`：这是整理时对本地训练环境的核对，完整历史 pip freeze 没有保留；checkpoint model card 另证实 PEFT 0.17.1。

下列命令从交付包根目录执行。把 `COURSE_ROOT` 替换成原版学生包路径，`BASE_DIR` 替换成已单独准备、与 manifest 哈希一致的公开 base 路径，`WORK_DIR` 替换成新的输出目录。程序不会下载模型。

先核查数据和 tokenizer，不创建模型、不做优化：

```text
python -X utf8 training/verify_training.py --course-root COURSE_ROOT --base BASE_DIR
```

仅重建所选 adapter 所需的轮次：

```text
python -X utf8 training/train_lora.py --course-root COURSE_ROOT --base BASE_DIR --out WORK_DIR/run1 --epochs 2 --batch 2 --accum 6 --lr 0.0002

python -X utf8 training/train_lora.py --course-root COURSE_ROOT --base BASE_DIR --out WORK_DIR/run2 --epochs 1 --batch 2 --accum 8 --lr 0.0001 --resume-adapter WORK_DIR/run1/epoch-2 --augmentation training/data/adapter_augmentation.jsonl --augmentation-max 240 --choice-data training/data/preference_augmentation.jsonl --choice-max 240
```

`train_lora.py` 是可移植重建入口：保留实际训练数学、seed、打乱、48 条局部长度分桶、累积和保存方式，只调整输入路径并通过历史配方重建基础 prompt。run2 会新建 AdamW，而不是恢复 run1 optimizer 状态，与原始代码一致。`original_scripts/fit_adapter.py` 是保留的脚本快照，包含后来增加的可选功能；不能宣称它就是初次启动时逐字冻结的版本。当前所选两阶段不使用这些后加功能。CUDA/后端浮点差异仍可能使重新训练的权重不逐字相同。

## 表与子句模型

两者只在原版 480 道 TRAIN 上拟合。子句模型是 22 类结构的正则化二元逻辑回归，250 次优化步骤；表模型是 55 棵最大深度 3 的提升树。按数据库 schema 的 SHA256 分为五折，原始 OOF 记录保存在 `records/clauses_training_oof.json`、`records/table_training_oof.json`。来源及冻结模型哈希见 `records/nonllm_training.json`。

```text
python -X utf8 training/fit_clause_prior.py --course-root COURSE_ROOT --out WORK_DIR/nonllm
python -X utf8 training/fit_table_selection.py --course-root COURSE_ROOT --out WORK_DIR/nonllm
```

输出位于新目录的 `submission/` 和 `experiments/`，不会覆盖交付包的冻结模型。此处的拟合脚本只做路径适配；原始算法快照另存于 `original_scripts/`，所需特征实现放在 `source/`。

如果要重新生成派生语料，应在原课程包的独立副本中恢复历史 `experiments/`、`submission/` 布局，再使用 `original_scripts/augment_adapter.py`、`augment_preference.py` 和 `collect_train.py`。历史候选模块后来有演化，因此不承诺从当前候选收集器重新生成的全标签库逐字相同。重建所选 LoRA 应直接使用本包保留、哈希吻合的派生语料。

数据与基础模型归属原课程包及其 Spider/Qwen 来源。验证/测试成绩仅用于评测与选择，不作为这些训练样本或监督标签。
