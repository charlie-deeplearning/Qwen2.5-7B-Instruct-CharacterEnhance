#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/../load_env.sh"

cd "$SCRIPT_DIR"
python extract_pippa.py "$@"
echo ""
read -p "按 Enter 退出..."
