#!/usr/bin/env bash
# Video-R1 SFT：使用物理 GPU 0,1,2,4,6（共 5 张）做 5 进程 DDP。
# 用法（在 Video-R1-main 仓库根目录执行）:
#   bash ./src/scripts/run_sft_video_5gpu_01246.sh
# 计算节点上请先: module load CUDA/12.0 && conda activate ljl
# 若课题组规定单次最多 2 卡，请改 CUDA_VISIBLE_DEVICES 与 nproc_per_node 为 2。

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}/src/r1-v"

# 可选：调试日志
export DEBUG_MODE="${DEBUG_MODE:-false}"
export LOG_PATH="${LOG_PATH:-./debug_sft_5gpu.log}"

# 计算节点一般不走代理；若在登录节点跑需联网再自行 export
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy 2>/dev/null || true

# HuggingFace 离线读共享缓存（CLIP 等）；按你服务器路径修改
export HF_HOME="${HF_HOME:-/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/pretrained/hf_home}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

# 物理卡 0,1,2,4,6 → 进程内可见为 cuda:0..cuda:4
export CUDA_VISIBLE_DEVICES=0,1,2,4,6

MODEL_PATH="${MODEL_PATH:-/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/pretrained/Qwen2.5-VL-7B-Instruct}"
OUT_DIR="${OUT_DIR:-./log/sft_5gpu_$(date +%Y%m%d_%H%M%S)}"

torchrun --nproc_per_node=5 \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --master_port=12349 \
  src/open_r1/sft_video.py \
  --output_dir "${OUT_DIR}" \
  --model_name_or_path "${MODEL_PATH}" \
  --dataset_name "./Video-R1-data/Video-R1-COT-165k.json" \
  --deepspeed local_scripts/zero2.json \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 2 \
  --learning_rate 1e-6 \
  --logging_steps 1 \
  --bf16 \
  --report_to none \
  --gradient_checkpointing true \
  --attn_implementation flash_attention_2 \
  --num_train_epochs 1 \
  --run_name Video-R1-SFT-5gpu \
  --save_steps 1000 \
  --max_grad_norm 5 \
  --save_only_model true
