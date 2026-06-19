# QLoRA 微调 Qwen2.5-7B-Instruct — 训练报告

## 1. QLoRA 原理

QLoRA 是 LoRA + 量化的组合方案，核心目标是在消费级 GPU 上微调 7B 级大模型。

### 1.1 4-bit NF4 量化

预训练权重以 BF16（2 字节/参数）存储，7B 模型仅权重就占 ~14GB，加上优化器状态和激活值远超出 16GB 显存。QLoRA 将冻结的预训练权重量化到 4-bit，每个参数仅占 0.5 字节。

NF4（NormalFloat4）是一种专为正态分布数据设计的 4-bit 编码。神经网络权重近似服从正态分布，NF4 在分布密集区域分配更多量化等级，比标准 INT4 信息损失更小。

### 1.2 双重量化

量化会引入额外的量化常数（scale + zero point，每个 4-bit 块一组）。双重量化对这批常数再做一次 8-bit 量化，额外节省 ~0.4 bit/参数。

### 1.3 LoRA 低秩适配

核心假设：预训练模型适配下游任务时，权重更新矩阵 `ΔW` 是低秩的。训练时冻结基座权重 `W`，只优化两个小矩阵：`ΔW = A × B`，其中 `A ∈ R^{d×r}`、`B ∈ R^{r×d}`，`r ≪ d`。

**参数量**：以 Qwen2.5-7B 的 `hidden_size=3584` 为例，注意力层投影矩阵 `W ∈ R^{3584×3584}` 有 12.8M 参数。LoRA 后只需 `2 × 3584 × 8 = 57,344` 个可训练参数，约为原来的 0.45%，大幅降低显存和计算量。

### 1.4 Paged AdamW 8-bit

优化器状态占显存大头（AdamW 存 2 个动量/二阶矩，每个参数各 4 字节）。`paged_adamw_8bit` 将优化器状态量化为 8-bit，并在显存紧张时将状态页卸载到 CPU 内存。

### 1.5 Completion-only Loss

SFT 训练中仅对 assistant 回复部分计算 loss，prompt 部分被 mask（标签设为 -100）。使用 `DataCollatorForCompletionOnlyLM`，自动识别 `<|im_start|>assistant\n` 标记并屏蔽之前所有 token：

```
<|im_start|>user          ← mask
{prompt}                  ← mask
<|im_end|>                ← mask
<|im_start|>assistant     ← mask
{completion}              ← ✅ 计算 loss
<|im_end|>                ← ✅ 计算 loss
```

### 1.6 显存占用估算

| 组件 | 精度 | 大小 |
|---|---|---|
| 基座权重（冻结） | 4-bit NF4 | ~3.5 GB |
| LoRA 适配器（训练） | BF16 | ~0.05 GB |
| 优化器状态 | 8-bit paged | ~0.1 GB |
| 激活值 + 梯度 | BF16 | ~8-10 GB |
| **总计** | | **~13 GB** |

RTX 5080 16GB 可稳定运行，留有余量。

---

## 2. 基座选择与训练设置

### 2.1 基座模型

**Qwen2.5-7B-Instruct** — 阿里通义千问 2.5 系列的 7B 参数指令微调模型。

选择理由：
- 原生支持中英双语，契合 PIPPA 角色扮演数据集的双语需求
- ChatML 格式，vLLM 等主流推理库原生支持，部署时无需额外适配
- 7B 规模在消费级 GPU 上可 QLoRA 微调，同时推理时角色扮演能力足够
- 生态成熟，transformers/peft/trl 完整支持

### 2.2 数据集

PIPPA 人类角色扮演对话数据集，经三步流水线处理：

| 步骤 | 脚本 | 输出 |
|---|---|---|
| 提取 | `extract_pippa.py` | 英文中间数据（~2000 条，轮数分层采样） |
| 翻译 | `translate_extracted.py` | 中文中间数据（EN→ZH，标记保全翻译） |
| 填模板 | `construct_prompts.py` | EN/ZH 对齐后填 ChatML 模板 |

最终训练集：**3044 条**（EN 1522 + ZH 1522），评估集 5% 随机划分（~152 条）。

轮数分布覆盖 3-5 轮到 51+ 轮的五个分段，保证模型见过不同对话深度的上下文。训练时 `MAX_SEQ_LENGTH=2048`，超出此长度的对话从头部截断（保留最新的消息和 assistant 回复），大部分中等轮数以下的样本保持完整，少数长对话被截断。

### 2.3 训练超参数

| 参数 | 值 | 说明 |
|---|---|---|
| `LORA_R` | 8 | LoRA 秩，小数据集低秩防过拟合 |
| `LORA_ALPHA` | 16 | 缩放因子，α/r=2 为常用比例 |
| `LORA_DROPOUT` | 0 | 不用 dropout，训练不充分时 dropout 反而不利 |
| `LEARNING_RATE` | 5e-5 | QLoRA 常规范围 1e-4~5e-5 |
| `WARMUP_RATIO` | 0.03 | 前 3% 步（~43 步）线性预热 |
| `LR_SCHEDULER` | cosine | 余弦退火，平滑降至接近 0 |
| `BATCH_SIZE` | 2 | RTX 5080 16GB 可用最大 batch |
| `GRAD_ACCUM` | 1 | 有效 batch = 2，小 batch 引入有益噪声 |
| `MAX_SEQ_LENGTH` | 2048 | PIPPA 对话截断长度，覆盖多数场景 |
| `NUM_EPOCHS` | 1 | 单 epoch，3044 样本共 1446 步 |
| `OPTIMIZER` | paged_adamw_8bit | 8-bit 优化器状态，支持 CPU offload |
| `BF16` | True | BF16 混合精度训练 |
| `GRADIENT_CHECKPOINTING` | True | 以计算换显存，不存全部激活值 |

### 2.4 日志与续训机制

- **日志**：`LOGGING_STEPS=20`，每 20 步写一条 train 记录到 `output/training_log.jsonl`
- **评估**：`EVAL_STEPS=200`，每 200 步在 ~152 条的 eval 集上评估（`per_device_eval_batch_size=1`）
- **保存**：`SAVE_STEPS=200`，每 200 步保存一次 checkpoint，保留最近 4 个
- **续训**：`trainer.train(resume_from_checkpoint=latest)` 自动从最大步数的 checkpoint 恢复权重、优化器状态和 scheduler 状态
- **`--reset-step`**：续训时用代码中的 `EVAL_STEPS`/`SAVE_STEPS`/`LOGGING_STEPS` 覆盖 checkpoint 中保存的旧值，用于续训过程中调整三个 step 间隔

---

## 3. 训练过程

训练完成 1446 步（1 epoch，3044 条样本）。关键指标变化：

```
Train loss:  2.795 → 1.856
Eval loss:   2.628 → 1.963  (best 1.962 @ step 1400)
Perplexity:  13.85 → 7.11
Accuracy:    0.484 → 0.536  (eval_mean_token_accuracy)
```

### 3.1 Loss 下降趋势

训练大致分为三个阶段：

- **快速下降（step 0–40）**：eval loss 从 2.628 骤降至 2.130，模型从通用指令格式快速适配 ChatML 角色扮演格式
- **稳定收敛（step 40–600）**：eval loss 从 2.130 缓慢降至 1.984，train loss 在 1.93–2.12 间正常波动，未出现过拟合
- **平台期（step 600–1446）**：eval loss 从 1.984 微降至 1.962，200 步间隔仅降 ~0.005。r=8 的 LoRA 在 ~3000 条样本上适配接近饱和

### 3.2 训练稳定性

梯度范数在 1.22–3.50 间波动，无梯度爆炸。前半段 eval 每 20 步执行一次（密集监控），step 400 后通过 `--reset-step` 调整为 200 步/次，eval 时间稳定在 ~83 秒。单次训练步耗时约 4–5 秒，总计约 2.5 小时。