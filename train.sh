#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/load_env.sh"

cd "$SCRIPT_DIR"
python -u train.py "$@" 2>&1 | tee train.log
echo ""
read -p "按 Enter 退出..."
