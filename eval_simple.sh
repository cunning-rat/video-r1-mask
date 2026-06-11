#!/bin/bash
# 六套测试 benchmark（mvbench / tempcompass / videomme / videommmu / vsibench / mmvu）
#
# 用法（必须在仓库根目录：内含 src/eval_bench.py，例如 …/Video-R1-main）
#
#   本机直接跑：
#     export MODEL_PATH=/路径/含config.json的模型
#     export FILE_NAME=任意输出后缀名
#     bash eval_simple.sh
#
#   集群排队（jsd / a800x 示例）：
#     cd …/Video-R1-main
#     export MODEL_PATH=…  FILE_NAME=…
#     yhbatch eval_simple.sh
#
#   只跑部分集（可选）：
#     export EVAL_DATASETS=videomme,tempcompass
#
#SBATCH -J eval-test
#SBATCH -p a800x
#SBATCH -N 1
#SBATCH --gres=gpu:a800:1
#SBATCH -o %j.eval.out
#SBATCH -e %j.eval.err

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  cd "$SLURM_SUBMIT_DIR"
else
  cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

JS_ROOT="${JS_ROOT:-/XYAIFS00/HDD_POOL/lzu_jsdang/lzu_jsdang_1}"
MODEL_PATH="${MODEL_PATH:-${JS_ROOT}/pretrained/Qwen2.5-VL-7B-COT-SFT}"
FILE_NAME="${FILE_NAME:-qwen25vl_7b_cot_sft}"
EVAL_DATASETS="${EVAL_DATASETS:-}"

if [[ ! -f ./src/eval_bench.py ]]; then
  echo "ERROR: 请在仓库根目录执行（当前 $(pwd)，缺少 ./src/eval_bench.py）" >&2
  exit 1
fi

if [[ -f /APP/u22/ai_x86/toolshs/set-XY-I.sh ]]; then
  # shellcheck source=/dev/null
  source /APP/u22/ai_x86/toolshs/set-XY-I.sh
fi

source "$(dirname "$(which conda)")/../etc/profile.d/conda.sh"
conda activate ljlenv

export PYTHONNOUSERSITE=1
unset PYTHONPATH
unset PYTHONHOME
export HF_HOME="${HF_HOME:-${JS_ROOT}/data/hf_cache}"
mkdir -p "${HF_HOME}/datasets" "${HF_HOME}/hub"

export DECORD_EOF_RETRY_MAX="${DECORD_EOF_RETRY_MAX:-65536}"
export FORCE_QWENVL_VIDEO_READER=decord
export DECORD_NUM_THREADS=1
export QWEN_VL_VIDEO_DECODE_LOCK_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}"
export EVAL_GPU_MEM_UTIL="${EVAL_GPU_MEM_UTIL:-0.72}"
export EVAL_VLLM_ENFORCE_EAGER="${EVAL_VLLM_ENFORCE_EAGER:-1}"

EXTRA=()
[[ -n "$EVAL_DATASETS" ]] && EXTRA=(--datasets "$EVAL_DATASETS")

echo "[eval_simple] pwd=$(pwd) MODEL_PATH=$MODEL_PATH FILE_NAME=$FILE_NAME JOBID=${SLURM_JOB_ID:-local}" >&2

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" exec python -u ./src/eval_bench.py \
  --model_path "$MODEL_PATH" \
  --file_name "$FILE_NAME" \
  "${EXTRA[@]}"
