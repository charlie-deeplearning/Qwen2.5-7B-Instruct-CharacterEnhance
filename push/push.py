"""
推送合并后的模型到 HuggingFace Hub。

用法：直接运行 `./push.sh`，或在 `push.py` 中修改配置后 `python push.py`

前置条件：
    1. 已运行 merge/merge.sh 生成合并模型
    2. 设置环境变量 HF_TOKEN（Write 权限），或已登录 HuggingFace：huggingface-cli login
"""

import argparse, os, sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from huggingface_hub import HfApi, create_repo

SCRIPT_DIR = Path(__file__).resolve().parent

# ── 配置 ──
MODEL_PATH    = "A:/Models/Qwen_Qwen2.5-7B-Instruct_CharacterEnhance"  # 合并后的模型目录
REPO_ID       = "Qwen2.5-7B-Instruct-CharacterEnhance"                # HuggingFace repo ID（默认不带 username，自动用当前登录用户）
REPO_TYPE     = "model"                                                # model / dataset / space
PRIVATE       = False                                                  # True = 私有仓库
COMMIT_MSG    = "Upload QLoRA fine-tuned character role-play model"

# ── 可选：模型卡 extras ──
CARD_DATA = {
    "language": ["en", "zh"],
    "license": "apache-2.0",
    "pipeline_tag": "text-generation",
    "base_model": "Qwen/Qwen2.5-7B-Instruct",
    "tags": ["roleplay", "character", "dialogue", "bilingual", "qwen", "qlora", "peft", "pipa"],
}


def main():
    parser = argparse.ArgumentParser(description="Push merged model to HuggingFace Hub")
    parser.add_argument("--repo", type=str, default=None, help=f"HuggingFace repo ID（默认: {REPO_ID}）")
    parser.add_argument("--private", action="store_true", default=PRIVATE, help="创建私有仓库")
    parser.add_argument("--message", type=str, default=COMMIT_MSG, help="Commit 信息")
    args = parser.parse_args()

    repo_id = args.repo or REPO_ID

    if not os.path.isdir(MODEL_PATH):
        print(f"[error] 模型目录不存在: {MODEL_PATH}")
        print("[hint] 请先运行 merge.sh 生成合并模型")
        sys.exit(1)

    # 读取 token：优先环境变量，其次 huggingface-cli 缓存
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        print(f"[info] 从环境变量读取 HF_TOKEN")

    api = HfApi()

    try:
        whoami = api.whoami(token=token)
        print(f"[info] 已登录: {whoami['name']}")
    except Exception as e:
        print(f"[error] 未登录或 token 无效: {e}")
        print("[hint] 设置环境变量 HF_TOKEN，或运行 huggingface-cli login")
        sys.exit(1)

    # 如果 repo_id 不含 /，自动补上用户名
    if "/" not in repo_id:
        repo_id = f"{whoami['name']}/{repo_id}"
        print(f"[info] repo_id → {repo_id}")

    # 创建 / 确认 repo
    try:
        url = create_repo(
            repo_id=repo_id,
            repo_type=REPO_TYPE,
            private=args.private,
            exist_ok=True,
            token=token,
        )
        print(f"[info] repo 就绪: {url}")
    except Exception as e:
        print(f"[error] 创建 repo 失败: {e}")
        sys.exit(1)

    # 检查 README
    readme_path = os.path.join(MODEL_PATH, "README.md")
    if not os.path.isfile(readme_path):
        print("[warn] 模型目录中没有 README.md，建议先创建模型卡")

    # 上传
    print(f"[info] 开始上传 {MODEL_PATH} → {repo_id} ...")
    try:
        api.upload_folder(
            folder_path=MODEL_PATH,
            repo_id=repo_id,
            repo_type=REPO_TYPE,
            commit_message=args.message,
            token=token,
        )
        print(f"[info] 上传完成！https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"[error] 上传失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
