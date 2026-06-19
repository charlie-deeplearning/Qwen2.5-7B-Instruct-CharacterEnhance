"""
QLoRA 微调 Qwen2.5-7B-Instruct（精简版）
依赖: pip install transformers peft bitsandbytes accelerate trl datasets
"""

import json, logging, os, random, sys, time, warnings
import numpy as np
import torch

# ── 输出净化：关进度条、关警告、锁编码 ──
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["ACCELERATE_LOG_LEVEL"] = "error"
logging.getLogger("torch").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("accelerate").setLevel(logging.ERROR)
logging.getLogger("datasets").setLevel(logging.ERROR)
logging.getLogger("trl").setLevel(logging.ERROR)
# UTF-8 输出，防止中文乱码
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
# expandable_segments removed — on Windows it forces slow cudaMalloc per tensor

from datasets import concatenate_datasets, load_dataset, load_from_disk
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback,
    logging as hf_logging,
)
from trl import SFTConfig, SFTTrainer
hf_logging.set_verbosity_error()

# ── 配置 ──
MODEL_ID          = "A:/Models/Qwen_Qwen2.5-7B-Instruct"
DATA_FILES        = ["./construct_prompt/prompt/prompt_en.jsonl",
                     "./construct_prompt/prompt/prompt_zh.jsonl"]
OUTPUT_DIR        = "./output"
TOKENIZED_DIR     = "./tokenized_data"
MAX_SEQ_LENGTH    = 2048
LORA_R            = 8
LORA_ALPHA        = 16
LORA_DROPOUT      = 0
NUM_EPOCHS        = 1
BATCH_SIZE        = 2
GRAD_ACCUM        = 1
LEARNING_RATE     = 5e-5
WARMUP_RATIO      = 0.03
LOGGING_STEPS     = 20
SAVE_STEPS        = 200
EVAL_STEPS        = 200
SAVE_TOTAL_LIMIT  = 4
RESET_STEPS       = "--reset-step" in sys.argv   # 续训时用代码配置覆盖 state 中的旧 step 值
SEED              = 13


# ── 回调：日志写入文件 + 每步计时 ──
class TrainStateLogger(TrainerCallback):
    def __init__(self, log_path):
        self._path = log_path
        self._file = None
        self._last_log_time = None
        self._steps_since_log = 0

    def on_train_begin(self, args, state, control, **kwargs):
        # 续训时用代码配置覆盖 state 中的旧 step 值（DefaultFlowCallback 读 state 而非 args）
        if RESET_STEPS and state.global_step > 0:
            state.eval_steps = args.eval_steps
            state.save_steps = args.save_steps
            state.logging_steps = args.logging_steps
            print(f"[info] reset steps from state: eval={state.eval_steps} save={state.save_steps} log={state.logging_steps}")
        # 续训时裁剪旧日志，移除 > 当前 step 的记录（checkpoint 未覆盖的部分）
        if state.global_step > 0 and os.path.isfile(self._path):
            kept = []
            with open(self._path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        if json.loads(line).get("step", 0) <= state.global_step:
                            kept.append(line)
                    except json.JSONDecodeError:
                        continue
            with open(self._path, "w", encoding="utf-8") as f:
                f.writelines(kept)
        self._file = open(self._path, "a", encoding="utf-8")
        self._last_log_time = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        self._steps_since_log += 1

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and self._file:
            record = {"step": state.global_step, **logs}
            json.dump(record, self._file, ensure_ascii=False)
            self._file.write("\n")
            self._file.flush()

            now = time.time()
            elapsed = now - self._last_log_time
            is_eval = record.get('loss') is None and record.get('eval_loss') is not None

            loss_str = f"loss={record['loss']:.4f}" if record.get('loss') is not None else ""
            eval_str = f"eval_loss={record['eval_loss']:.4f}" if record.get('eval_loss') is not None else ""
            msg = " ".join(filter(None, [loss_str, eval_str]))

            if is_eval:
                timing = f"{elapsed:.1f}s (eval)"
            else:
                timing = f"{elapsed:.1f}s (train)"

            if msg:
                print(f">>> step {record['step']:>5d}  {msg}  |  {timing}", flush=True)

            self._last_log_time = now
            self._steps_since_log = 0

    def on_train_end(self, args, state, control, **kwargs):
        if self._file:
            self._file.close()


# ── 数据预处理：拼成 ChatML，保留 prompt/completion 列 ──
def format_chatml(example):
    """SFTTrainer 会自动对 prompt 部分 mask loss"""
    return {
        "prompt":     f"<|im_start|>user\n{example['prompt']}<|im_end|>\n<|im_start|>assistant\n",
        "completion": f"{example['completion']}<|im_end|>",
    }


# ── 主流程 ──
def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Flash Attention 2 (needs triton), fallback to SDPA
    try:
        import triton  # noqa: F401
        _attn = "flash_attention_2"
        print("[info] using Flash Attention 2")
    except ImportError:
        _attn = "sdpa"
        print("[info] Flash Attention 2 not available (Windows), using SDPA")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        ),
        device_map="auto",
        dtype=torch.bfloat16,
        attn_implementation=_attn,
    )
    print("[info] model loaded")

    # 数据集缓存
    if os.path.isdir(TOKENIZED_DIR):
        print("[info] loading cached dataset...")
        train_ds = load_from_disk(os.path.join(TOKENIZED_DIR, "train"))
        eval_ds = load_from_disk(os.path.join(TOKENIZED_DIR, "eval"))
        print(f"[info] train={len(train_ds)}  eval={len(eval_ds)}")
    else:
        ds = concatenate_datasets([
            load_dataset("json", data_files=f, split="train") for f in DATA_FILES
        ])
        ds = ds.map(format_chatml)
        ds = ds.train_test_split(test_size=0.05, seed=SEED)
        train_ds, eval_ds = ds["train"], ds["test"]
        train_ds.save_to_disk(os.path.join(TOKENIZED_DIR, "train"))
        eval_ds.save_to_disk(os.path.join(TOKENIZED_DIR, "eval"))
        print(f"[info] dataset cached to {TOKENIZED_DIR} (train={len(train_ds)} / eval={len(eval_ds)})")

    log_cb = TrainStateLogger(os.path.join(OUTPUT_DIR, "training_log.jsonl"))
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        ),
        args=SFTConfig(
            output_dir=OUTPUT_DIR,
            max_length=MAX_SEQ_LENGTH,
            truncation_mode="keep_end",  # 保留 assistant 回复（右侧）
            num_train_epochs=NUM_EPOCHS,
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRAD_ACCUM,
            learning_rate=LEARNING_RATE,
            warmup_ratio=WARMUP_RATIO,
            logging_steps=LOGGING_STEPS,
            save_steps=SAVE_STEPS,
            save_total_limit=SAVE_TOTAL_LIMIT,
            eval_strategy="steps",
            eval_steps=EVAL_STEPS,
            per_device_eval_batch_size=1,  # eval 逐条处理，防 OOM
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            bf16=True,
            optim="paged_adamw_8bit",
            lr_scheduler_type="cosine",
            gradient_checkpointing=True,  # 5080 16GB + QLoRA + bs=2 + seq=2048 够用；若 OOM 改回 True
            dataloader_pin_memory=True,
            dataloader_num_workers=0,  # Windows spawn 多进程吃内存，单进程最稳
            padding_free=False,  # SDPA 不兼容 packing
            disable_tqdm=True,
            seed=SEED,
        ),
    )

    trainer.add_callback(log_cb)

    # 断点续训检测
    ckpts = sorted(
        [d for d in os.listdir(OUTPUT_DIR) if d.startswith("checkpoint-")],
        key=lambda x: int(x.split("-")[-1]),
    ) if os.path.isdir(OUTPUT_DIR) else []
    resume_from = ckpts[-1] if ckpts else None
    if resume_from:
        print(f"[info] resume from {resume_from}")
    else:
        print("[info] new training")

    print("[info] training started...")
    trainer.train(resume_from_checkpoint=os.path.join(OUTPUT_DIR, resume_from) if resume_from else False)
    trainer.save_model(OUTPUT_DIR)
    print("[info] training complete")


if __name__ == "__main__":
    main()