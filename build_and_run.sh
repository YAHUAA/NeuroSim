#!/usr/bin/env bash
# NeuroSim: 编译并执行
# 1. 进入 NeuroSIM 中 make
# 2. 回到 NeuroSim 中执行 layer_record_<model>/trace_command.sh
# 用法: ./build_and_run.sh [model]  默认 model=vgg8

set -e
MODEL="${1:-vgg8}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "========== 1. 进入 NeuroSIM 中 make =========="
cd NeuroSIM
make -j$(nproc) || { echo "编译失败"; exit 1; }
echo "编译完成"
echo ""

echo "========== 2. 回到 NeuroSim 中执行 (model=$MODEL) =========="
cd "$ROOT"
TRACE_SCRIPT="./layer_record_${MODEL}/trace_command.sh"
if [[ ! -f "$TRACE_SCRIPT" ]]; then
    echo "错误: $TRACE_SCRIPT 不存在，请先运行 inference.py 生成 layer_record" >&2
    exit 1
fi
bash "$TRACE_SCRIPT"
