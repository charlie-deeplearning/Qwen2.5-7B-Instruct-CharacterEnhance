"""
训练过程可视化：读取最新的 training_log.jsonl，生成典型训练曲线图。

用法：直接运行 `python train_plot.py`，图片保存到 train_pic/ 目录。
"""

import json, os, sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")  # 无 GUI 后端
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── 配置 ──
LOG_DIR      = "./output"
PIC_DIR      = "./train_pic"
LOG_FILE     = "training_log.jsonl"
FIG_DPI      = 150
FIG_FORMAT   = "png"

# 尝试设置中文字体
for _font in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei"]:
    try:
        matplotlib.font_manager.findfont(_font, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [_font, "DejaVu Sans"]
        break
    except Exception:
        continue


def _find_latest_log() -> Path | None:
    """在 LOG_DIR 下找最新的 training_log.jsonl"""
    candidates = list(Path(LOG_DIR).glob(f"**/{LOG_FILE}"))
    if not candidates:
        return None
    # 优先选 checkpoint 目录下的，再选 output 根目录的
    ckpt_logs = [p for p in candidates if "checkpoint" in str(p.parent)]
    if ckpt_logs:
        # 取修改时间最新的（可能在训练中持续写入）
        return max(ckpt_logs, key=lambda p: p.stat().st_mtime)
    return max(candidates, key=lambda p: p.stat().st_mtime)


def load_logs(path: Path) -> tuple[list[dict], list[dict]]:
    """读取 JSONL，返回 (train_records, eval_records)"""
    train, evals = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "loss" in r:
                train.append(r)
            elif "eval_loss" in r:
                evals.append(r)
    return train, evals


def plot_all(train: list[dict], evals: list[dict], out_dir: Path):
    """生成 2×2 训练曲线图"""
    out_dir.mkdir(parents=True, exist_ok=True)

    train_steps = [r["step"] for r in train]
    eval_steps  = [r["step"] for r in evals]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("QLoRA Fine-tuning — Qwen2.5-7B-Instruct on PIPPA", fontsize=14, fontweight="bold")

    # ── 1. Loss ──
    ax = axes[0, 0]
    ax.plot(train_steps, [r["loss"] for r in train], alpha=0.5, linewidth=0.6, color="#1f77b4", label="train loss")
    ax.plot(eval_steps, [r["eval_loss"] for r in evals], marker="o", markersize=4, linewidth=1.5, color="#d62728", label="eval loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Evaluation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    # 标注 best eval
    if evals:
        best = min(evals, key=lambda r: r["eval_loss"])
        ax.annotate(f"best eval: {best['eval_loss']:.4f} @ step {best['step']}",
                    xy=(best["step"], best["eval_loss"]),
                    xytext=(0, -20), textcoords="offset points",
                    fontsize=8, color="#d62728",
                    arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8))

    # ── 2. Learning Rate ──
    ax = axes[0, 1]
    lr_values = [r["learning_rate"] for r in train]
    ax.plot(train_steps, lr_values, linewidth=1.2, color="#2ca02c")
    ax.set_xlabel("Step")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule (cosine)")
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))

    # ── 3. Gradient Norm ──
    ax = axes[1, 0]
    ax.plot(train_steps, [r["grad_norm"] for r in train], alpha=0.6, linewidth=0.5, color="#9467bd")
    ax.set_xlabel("Step")
    ax.set_ylabel("Gradient Norm")
    ax.set_title("Gradient Norm")
    ax.grid(True, alpha=0.3)

    # ── 4. Mean Token Accuracy ──
    ax = axes[1, 1]
    ax.plot(train_steps, [r["mean_token_accuracy"] for r in train], alpha=0.5, linewidth=0.6, color="#1f77b4", label="train")
    ax.plot(eval_steps, [r["eval_mean_token_accuracy"] for r in evals], marker="o", markersize=4, linewidth=1.5, color="#d62728", label="eval")
    ax.set_xlabel("Step")
    ax.set_ylabel("Accuracy")
    ax.set_title("Mean Token Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = out_dir / f"training_curves.{FIG_FORMAT}"
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[info] saved: {path}")


def plot_loss_detail(train: list[dict], evals: list[dict], out_dir: Path):
    """单独的大图：Loss 曲线（用于细看）"""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot([r["step"] for r in train], [r["loss"] for r in train],
            alpha=0.4, linewidth=0.5, color="#1f77b4", label="train loss")
    ax.plot([r["step"] for r in evals], [r["eval_loss"] for r in evals],
            marker="o", markersize=5, linewidth=1.8, color="#d62728", label="eval loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training & Evaluation Loss (detail)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    if evals:
        best = min(evals, key=lambda r: r["eval_loss"])
        ax.annotate(f"best={best['eval_loss']:.4f} @ {best['step']}",
                    xy=(best["step"], best["eval_loss"]),
                    xytext=(0, -20), textcoords="offset points",
                    fontsize=9, color="#d62728",
                    arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8))
    fig.suptitle("QLoRA Fine-tuning — Loss (detail)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = out_dir / f"loss_detail.{FIG_FORMAT}"
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[info] saved: {path}")


def main():
    log_path = _find_latest_log()
    if not log_path:
        print(f"[error] no {LOG_FILE} found uder {LOG_DIR}/")
        return

    print(f"[info] reading: {log_path}")
    train, evals = load_logs(log_path)
    print(f"[info] train records: {len(train)}, eval records: {len(evals)}")

    out_dir = Path(PIC_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_all(train, evals, out_dir)
    plot_loss_detail(train, evals, out_dir)
    print("[info] done")


if __name__ == "__main__":
    main()