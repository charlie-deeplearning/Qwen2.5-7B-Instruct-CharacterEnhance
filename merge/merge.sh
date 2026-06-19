#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/../load_env.sh"

cd "$SCRIPT_DIR"
python -u merge.py "$@" 2>&1 | tee merge.log
echo ""
read -p "按 Enter 退出..."