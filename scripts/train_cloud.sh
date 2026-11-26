#!/usr/bin/env bash
# 云端训练启动脚本（Linux / Colab / AutoDL / AWS 等）。
#
# 用法：
#   BACKEND=torch FILTERS=64 BLOCKS=6 GAMES=400 ITERS=20 bash scripts/train_cloud.sh
#
# 说明：
# - BACKEND=numpy 时只用 NumPy（CPU），BACKEND=torch 时用 PyTorch（GPU）。
# - 预训练：人类棋谱(data/human) + 规则教师生成的下棋思路种子。
# - 主训练：自对弈 RL + 优质对局复盘 + SFT 混合 batch + 可选 KL 锚定。
set -euo pipefail
cd "$(dirname "$0")/.."

BACKEND="${BACKEND:-numpy}"
FILTERS="${FILTERS:-32}"
BLOCKS="${BLOCKS:-3}"
GAMES="${GAMES:-200}"
ITERS="${ITERS:-10}"
PLAYOUTS="${PLAYOUTS:-50}"

echo "== 后端: ${BACKEND}  filters=${FILTERS} blocks=${BLOCKS} =="

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if [ "$BACKEND" = "torch" ]; then
  # Colab / 多数云镜像已自带 torch；没有则安装 CPU/CUDA 版
  python -m pip install torch --index-url https://download.pytorch.org/whl/cu121 \
    || python -m pip install torch
fi

echo "== 后端自检 =="
python -m gomoku_ai selftest --backend "${BACKEND}" --filters 8 --blocks 1

echo "== SFT 预训练（人类棋谱 + 下棋思路）=="
python -m gomoku_ai pretrain --backend "${BACKEND}" \
  --filters "${FILTERS}" --blocks "${BLOCKS}" --epochs 30 \
  --knowledge-games 200 --out "models/pretrained.npz"

echo "== 自对弈 RL + 复盘 + SFT 融合 =="
python -m gomoku_ai train --backend "${BACKEND}" \
  --filters "${FILTERS}" --blocks "${BLOCKS}" \
  --playouts "${PLAYOUTS}" --games-per-iter "${GAMES}" --iters "${ITERS}" \
  --batch-size 512 --pretrain-epochs 0 --resume "models/pretrained.npz" \
  --sft-ratio 0.25 --kl-beta 0.02 --knowledge-games 200 \
  --self-imitation-every 2

echo "== 完成：models/current.npz =="
