#!/bin/bash
# 加载 conda 环境 "character-enhance"
# 三个步骤脚本公用此文件，确保使用环境中的 python

# 通过当前 PATH 中的 conda 找到安装位置
CONDA_BASE=$(conda info --base 2>/dev/null)

if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
else
    echo "错误：找不到 conda，请确认已安装 miniconda3 / anaconda3"
    read -p "按 Enter 退出..."
    exit 1
fi

conda activate character-enhance || {
    echo "错误：conda 环境 'character-enhance' 不存在，请先创建"
    read -p "按 Enter 退出..."
    exit 1
}

# 修复 openssl_activate.sh 的路径 bug：bash 版脚本缺少 Library 子目录
# 优先用 certifi 的证书包（跨平台可靠），不可用则回退 Library 路径
CERTIFI_CERT=$(python -c "import certifi; print(certifi.where())" 2>/dev/null)
if [ -n "$CERTIFI_CERT" ] && [ -f "$CERTIFI_CERT" ]; then
    export SSL_CERT_FILE="$CERTIFI_CERT"
    export REQUESTS_CA_BUNDLE="$CERTIFI_CERT"
elif [ -f "${CONDA_PREFIX}/Library/ssl/cacert.pem" ]; then
    export SSL_CERT_FILE="${CONDA_PREFIX}/Library/ssl/cacert.pem"
    export REQUESTS_CA_BUNDLE="${CONDA_PREFIX}/Library/ssl/cacert.pem"
fi

# 关闭代理（httpx/openai 库会走 Windows 系统代理，导致 localhost 请求被发到 Clash）
export NO_PROXY="localhost,127.0.0.1,$NO_PROXY"
export no_proxy="localhost,127.0.0.1,$no_proxy"
