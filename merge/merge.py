"""
合并 LoRA checkpoint 到基座模型，输出完整模型。

用法：直接运行 `./merge.sh`，或在 `merge.py` 中修改配置后 `python merge.py`
"""

import os, sys, warnings

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── 配置 ──
MODEL_PATH  = "A:/Models/Qwen_Qwen2.5-7B-Instruct"   # 基座模型
def _find_best_checkpoint(output_dir="../output"):
    """取 eval_loss 最低的 checkpoint（best model），没有则取最新的。返回 (path, metric_info)"""
    if not os.path.isdir(output_dir):
        return None, None
    ckpt_dirs = sorted(
        [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")],
        key=lambda x: int(x.split("-")[-1]),
    )
    if not ckpt_dirs:
        return None, None

    best_ckpt = None
    best_metric = float("inf")
    best_step = None
    import json
    for d in ckpt_dirs:
        state_file = os.path.join(output_dir, d, "trainer_state.json")
        if os.path.isfile(state_file):
            try:
                with open(state_file, "r", encoding="utf-8") as f:
                    state = json.load(f)
                metric = state.get("best_metric")
                step = state.get("best_global_step")
                if metric is not None and metric < best_metric:
                    best_metric = metric
                    best_ckpt = d
                    best_step = step
            except Exception:
                continue

    if best_ckpt:
        info = f"eval_loss={best_metric:.4f} @ step {best_step}" if best_step is not None else f"eval_loss={best_metric:.4f}"
        return os.path.join(output_dir, best_ckpt), info
    # 都没有 trainer_state.json 就回退到最新的
    return os.path.join(output_dir, ckpt_dirs[-1]), "fallback (latest checkpoint)"


LORA_PATH, LORA_INFO = _find_best_checkpoint()  # LoRA checkpoint（自动取 eval_loss 最优）
OUTPUT_PATH = MODEL_PATH + "_CharacterEnhance" # 合并输出
os.makedirs(OUTPUT_PATH, exist_ok=True)

def main():
    if not LORA_PATH:
        print("[error] no checkpoint found in ./output/")
        return
    print(f"[info] best model: {LORA_PATH}  ({LORA_INFO})")
    print(f"[info] loading base model: {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    print("[info] base model loaded")

    print(f"[info] loading LoRA adapter: {LORA_PATH}")
    model = PeftModel.from_pretrained(model, LORA_PATH)
    print("[info] LoRA adapter loaded")

    print("[info] merging...")
    model = model.merge_and_unload()
    print("[info] merge complete")

    print(f"[info] saving merged model to: {OUTPUT_PATH}")
    model.save_pretrained(OUTPUT_PATH)
    tokenizer.save_pretrained(OUTPUT_PATH)
    print("[info] done")


if __name__ == "__main__":
    main()