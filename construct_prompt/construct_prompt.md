
# construct_prompt 使用说明

将 PIPPA 角色扮演数据集转换为模型微调用的 prompt，三步流水线：**提取 → 翻译 → 填模板**。

## 目录结构

```
construct_prompt/
├── construct_prompt.md           # 本文件
├── prompt_templates.py           # 模板定义
├── extract_pippa.py              # 步骤1：提取 PIPPA → 中间格式
├── translate_extracted.py        # 步骤2：翻译（EN → ZH）
├── construct_prompts.py          # 步骤3：填模板 → 最终 prompt
├── extract.sh / translate.sh / construct.sh   # 快捷脚本
├── .env.translate               # 翻译 API 配置（gitignore）
├── bin/                          # 中间数据（自动生成）
│   ├── pippa_deduped_extracted_en.jsonl
│   └── pippa_deduped_extracted_zh.jsonl
└── prompt/                       # 最终输出
    ├── prompt_en.jsonl
    └── prompt_zh.jsonl
```

## 依赖

```bash
conda create -n character-enhance python=3.11 -y
conda activate character-enhance
pip install openai
```

项目根目录的 `load_env.sh` 自动激活此环境。

## 快速开始

```bash
cd construct_prompt

# 步骤1：轮数分层采样（69 类别 × 5 轮数段 × 6 条 ≈ 2070 条）
./extract.sh --per-cat-round 6

# 步骤2：翻译（需先配置 .env.translate）
./translate.sh

# 步骤3：填模板（自动 EN/ZH 对齐）
./construct.sh
```

不加 `--per-cat-round` 则全量输出（约 354k 条样本）。

---

## 步骤1：提取 `bash extract.sh`

从 `../row_data/pippa_deduped.jsonl` 提取字段。**每个对话中所有合格的 assistant 回复位置都成为独立样本**，而非仅取最后一条。

### 处理流程

```
原始数据 (16,832 条)
  │
  ├── ① --sample N              截断（测试用）
  │
  ├── ② 对话截断                 --max-dialogue-chars（可选）
  │     从尾部删消息，保留头部（角色介绍和早期语境）
  │
  ├── ③ 质量过滤 + 多样本提取      最少 3 条 user（轮数段下限）
  │     ├── 有角色描述或示例对话？
  │     ├── 至少存在一个 assistant：前驱是 user 且前面 ≥ 3 条 user
  │     └── 每个合格 assistant 位置 → 一条样本
  │     ≈ 354,000 条原始样本（未截断时）
  │
  ├── ④ 轮数分层采样             --per-cat-round N（可选）
  │     按（类别, 轮数段）双层，候选池小的优先选
  │     受 --max-per-char / --max-per-entry / --seed 控制
  │
  ├── ⑤ * → () 转换              写入前统一转换动作表情
  │
  └── 写入 bin/pippa_deduped_extracted_en.jsonl
```

### 提取内容

| 字段 | 来源 | 说明 |
| --- | --- | --- |
| `character_profile` | `bot_description` + `bot_definitions` | `Character Description:` / `Example Dialogue:` 拼接 |
| `user_profile` | — | `"无"`（PIPPA 无用户信息） |
| `dialogue` | `conversation` | 该 assistant 之前所有消息，`is_human` → `user:` / `assistant:` |
| `completion` | 该 assistant 消息 | 训练目标（Y），前驱必须是 user |
| `categories` | `categories` | 原始类别标签列表 |
| `refer_category` | 采样时记录 | 被哪个类别选中（`--per-cat-round` 时有效） |
| `round_count` | 采样时计算 | dialogue 中 user 消息数 |
| `round_bucket` | 采样时计算 | 轮数段（3-5 / 6-10 / 11-20 / 21-50 / 51+） |

### 上下文截断

`--max-dialogue-chars N`：对话超过 N 字符时，从尾部逐条删除消息，保留头部（角色介绍和早期语境）。在质量过滤和样本提取之前统一执行，不会截断单条消息内容。

### 质量过滤

`check_entry_quality()` 检查截断后的对话（纯结构，无文本转换）：

1. 有角色信息（`bot_description` 或 `bot_definitions` 非空）
2. 至少存在一个 assistant：前驱是 user 且前面 ≥ 3 条 user

不满足则丢弃。**质量过滤在采样之前**，保证采样池已是合格数据。

### 多样本提取

不同于传统做法只取最后一条 assistant，`extract_samples()` 遍历截断后对话中**所有**符合条件的 assistant 位置（前驱是 user 且前面 ≥ 3 条 user），每个位置生成一条样本。每个对话的产样数量取决于其消息交替结构，长对话通常产出数十至上百条，覆盖从 3 轮到对话最大轮数的各段上下文。

### 轮数分层采样

`--per-cat-round N`：每个（类别, 轮数段）最多取 N 条。5 个轮数段：

| 段 | user 消息数 |
| --- | --- |
| 3-5 | 3 ~ 5 |
| 6-10 | 6 ~ 10 |
| 11-20 | 11 ~ 20 |
| 21-50 | 21 ~ 50 |
| 51+ | 51+ |

> **采样算法**：候选池小的优先选（组间顺序），组内按加权争议度做加权随机采样。争议度 = Σ(1/该组候选池大小)，争议度越低（专属样本/大池样本）权重越高、越优先被选中；争议度越高（被多个小池共享）权重越低，留给最缺它的组。详见 `sample_by_cat_round()`。

### 参数

按执行顺序：

| 参数 | 说明 | 默认 |
| --- | --- | --- |
| `--sample N` | 截取前 N 条原始条目 | `0`（全量） |
| `--max-dialogue-chars N` | dialogue 最大字符数（从尾截断） | `0`（不限） |
| `--per-cat-round N` | 每（类别, 轮数段）最多 N 条 | `0`（全量） |
| `--max-per-char N` | 每角色上限 | `5` |
| `--max-per-entry N` | 每对话上限（防长对话主导） | `3`（0=不限） |
| `--seed N` | 随机种子 | `13` |
| `--input PATH` | 输入路径 | `../row_data/pippa_deduped.jsonl` |
| `--output PATH` | 输出路径 | `bin/pippa_deduped_extracted_en.jsonl` |

---

## 步骤2：翻译 `bash translate.sh`

读取英文中间数据，调用 OpenAI 兼容接口翻译 `character_profile`、`dialogue`、`completion` 为中文。

### 配置

编辑 `.env.translate`（gitignore）：

```ini
BASE_URL=https://api.deepseek.com/v1     # 默认 http://localhost:8000/v1
API_KEY=sk-xxxx                          # 默认 not-needed
MODEL=deepseek-chat                      # 默认 qwen2.5-7b-instruct

BASE_URL_FALLBACK=http://localhost:8000/v1     # 可选，默认空（不用备用）
API_KEY_FALLBACK=not-needed
MODEL_FALLBACK=qwen2.5-7b-instruct

CONCURRENCY=1                            # 默认 1，主 API 最大并发请求数
CONCURRENCY_FALLBACK=1                   # 默认 1，备用 API 最大并发请求数
RETRY_COUNT=2                            # 默认 2，<SEG> 丢失最大重试次数
```

> 本地同时处理条目数（线程池大小）= `CONCURRENCY` + `CONCURRENCY_FALLBACK`。每个条目独立走四级降级。

### 标记切分

用正则把文本在七个标记边界切开，标记原样保留不翻译，只翻译纯文本段：

| 标记 | 说明 |
| --- | --- |
| `{{char}}: `、`{{char}}` | 角色名占位符 |
| `{{user}}: `、`{{user}}` | 用户名占位符 |
| `END_OF_DIALOG` | 示例对话结束 |
| `user: `、`assistant: ` | 对话消息前缀 |

三个字段的所有 text body 用 `<SEG>` 拼接，一次 API 调用完成全部翻译。

**切分 → 拼接 → 翻译 → 拼回 完整示例：**

原始文本（3 个字段合并），标记用 `[...]` 标注：

```
原文: Character Description:
      Arataki Itto is a loud oni from Inazuma.       ← text body ①
      [{{char}}] is always ready for ramen.          ← 标记被剥离

      [user: ]Hey Itto, want some ramen?              ← 标记剥离，剩 text ②
      [assistant: ]Hahaha! You know the way!          ← 标记剥离，剩 text ③

      Hahaha! You know the way!                       ← completion, text ④
```

标记剥离后，4 个 text body 用 `<SEG>` 拼接，发给 API：

```
SYSTEM: 你是一个专业的英文到中文翻译助手...
        ...
        6. 文本中的 <SEG> 是分隔符，必须原样保留

USER: 将以下英文翻译为中文，保留所有 <SEG> 分隔符：

      Character Description:
      Arataki Itto is a loud oni from Inazuma.
      <SEG> is always ready for ramen.<SEG>Hey Itto, want some ramen?<SEG>Hahaha! You know the way!<SEG>Hahaha! You know the way!
```

模型返回 `<SEG>` 拆分为 4 段译文，按原位置填回标记：

```
输出: 角色描述：
      荒泷一斗是来自稻妻的吵闹鬼族。
      {{char}} 随时准备吃拉面。

      user: 嘿一斗，想吃拉面吗？
      assistant: 哈哈哈！你懂我！
```

标记 100% 不丢失，模型从未见过它们。

### 降级策略

`<SEG>` 拼接一次调用是理想路径。模型偶尔不遵守指令丢失 `<SEG>`，触发四级降级：

```
① 主 API 拼接（<SEG> 丢失重试 RETRY_COUNT 次）
   └─ 失败 → ② 备用 API 拼接（重试 RETRY_COUNT 次）
               └─ 失败 → ③ 主 API 逐段（顺序，无嵌套线程池）
                           └─ 失败 → ④ 备用 API 逐段
                                       └─ 失败 → 该条目跳过，不写入
```

- **先穷尽拼接**：主/备 API 拼接都失败才降级逐段，拼接重试远比逐段省 token
- **`<SEG>` 丢失才重试**（模型随机性），API 调用失败（网络错误等）不重试直接降级
- **逐段顺序执行**，无嵌套线程池
- 四级全部失败的条目不写入输出文件，下次启动自动重试

### 断点续传

启动时读取输出文件已有 `id` 去重。每条翻译成功立即写盘（独立写入线程）。Ctrl+C 直接退出，已完成条目已落盘不丢失。

### 参数

| 参数 | 说明 | 默认 |
| --- | --- | --- |
| `--sample N` | 只翻译前 N 条 | `0`（全部） |
| `--input PATH` | 输入路径 | `bin/pippa_deduped_extracted_en.jsonl` |
| `--output PATH` | 输出路径 | `bin/pippa_deduped_extracted_zh.jsonl` |

日志文件自动写入 `--output` 同目录下的 `translate.log`。

---

## 步骤3：填模板 `bash construct.sh`

读取中英文中间数据，取 id 交集实现 EN/ZH 对齐，填入模板输出最终 prompt + completion。写入前自动 shuffle 打破采样顺序的同组聚集。

### 对话截断

`--max-dialogue-tokens N` 从头截断对话（去旧留新），按 `user:` / `assistant:` 消息边界删除，不截断单条消息。使用 tokenizer 精确计数，中英文统一 token 预算，不会因字符/token 比例不同而偏差。截断后自动重算 `round_count` / `round_bucket`。

```
原始对话 (28,971 chars, 132 轮)
  → --max-dialogue-tokens 3300
  → 截断后 (3,790 chars, 17 轮)
```

### EN/ZH 对齐

翻译失败会导致部分条目只有 EN。默认取双方 id 交集，保证 EN 和 ZH 一一对应。`--no-align` 跳过对齐。

### 模板

`prompt_templates.py` 中 `Role_Play_PROMPT_EN` / `Role_Play_PROMPT_ZH`，占位符：`{character_profile}` `{user_profile}` `{dialogue}`。

### 参数

| 参数 | 说明 | 默认 |
| --- | --- | --- |
| `--max-dialogue-tokens N` | dialogue 最大 token 数，从头截断 | `0`（不限） |
| `--max-cp-tokens N` | character_profile 示例对话最大 token 数 | `0`（不限） |
| `--model-path PATH` | tokenizer 模型路径 | `A:/Models/Qwen_Qwen2.5-7B-Instruct` |
| `--workers N` | 并发线程数 | `4` |
| `--en-only` / `--zh-only` | 单语言输出 | 关 |
| `--no-align` | 跳过 EN/ZH 对齐 | 关 |
| `--seed N` | shuffle 随机种子 | `13` |
| `--en-input PATH` | 英文输入 | `bin/pippa_deduped_extracted_en.jsonl` |
| `--zh-input PATH` | 中文输入 | `bin/pippa_deduped_extracted_zh.jsonl` |
| `--en-output PATH` | 英文输出 | `prompt/prompt_en.jsonl` |
| `--zh-output PATH` | 中文输出 | `prompt/prompt_zh.jsonl` |

---

## 最终输出格式

`prompt/prompt_en.jsonl` / `prompt/prompt_zh.jsonl`，每行一个 JSON：

```json
{
  "id": 0,
  "bot_name": "Kamisato Ayaka",
  "categories": ["Game", "Fantasy"],
  "refer_category": "Game",
  "round_count": 3,
  "round_bucket": "3-5",
  "lang": "en",
  "prompt": "Now, you are required to role-play...",
  "completion": "{\"response\": \"I'm doing great!\"}"
}
```

可直接用于模型微调。
