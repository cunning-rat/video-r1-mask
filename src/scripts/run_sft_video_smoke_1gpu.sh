#!/usr/bin/env bash
# Video-R1 SFT 单卡冒烟：验证环境/数据/CLIP 缓存，不跑完整 epoch。
# 用法（在 Video-R1-main 仓库根目录）:
#   bash ./src/scripts/run_sft_video_smoke_1gpu.sh
# 计算节点: module load CUDA/12.0 && conda activate ljl
# 可选: CUDA_VISIBLE_DEVICES=5 bash ./src/scripts/run_sft_video_smoke_1gpu.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}/src/r1-v"

export DEBUG_MODE="${DEBUG_MODE:-false}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy 2>/dev/null || true

export HF_HOME="${HF_HOME:-/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/pretrained/hf_home}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

# 默认只用一张物理卡；按需改数字
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"

MODEL_PATH="${MODEL_PATH:-/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/pretrained/Qwen2.5-VL-7B-Instruct}"
OUT_DIR="${OUT_DIR:-./log/sft_smoke_1gpu_$(date +%Y%m%d_%H%M%S)}"
MAX_STEPS="${MAX_STEPS:-10}"

# 单进程 python，不走 torchrun / 不写 deepspeed，避免单卡还要去配 ZeRO
python src/open_r1/sft_video.py \
  --output_dir "${OUT_DIR}" \
  --model_name_or_path "${MODEL_PATH}" \
  --dataset_name "./Video-R1-data/Video-R1-COT-165k.json" \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --learning_rate 1e-6 \
  --logging_steps 1 \
  --max_steps "${MAX_STEPS}" \
  --bf16 \
  --report_to none \
  --gradient_checkpointing true \
  --attn_implementation sdpa \
  --save_steps "${MAX_STEPS}"
