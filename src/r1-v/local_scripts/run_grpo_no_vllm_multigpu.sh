#!/usr/bin/env bash
# GRPO 多卡训练（非 vLLM，走 Qwen2VLGRPOTrainer + DeepSpeed ZeRO）。
# 用法：修改「EDIT ME」段落后执行：bash local_scripts/run_grpo_no_vllm_multigpu.sh
# 须在仓库的 src/r1-v 目录下启动，或把 WORKDIR 设为该目录的绝对路径。
set -euo pipefail

# ============ EDIT ME ============
CONDA_ENV="${CONDA_ENV:-ljlenv}"

# 可见 GPU 数量必须与 NPROC 一致
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-5,6,7}"
NPROC="${NPROC:-3}"

# 工程根目录（必须是 …/Video-R1-*/src/r1-v）
WORKDIR="${WORKDIR:-/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/codefile/liujinlong/Video-R1-mask/src/r1-v}"

MODEL_DIR="${MODEL_DIR:-/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/pretrained/new-Qwen2.5-VL-7B-structural-sft}"
DATA_JSON="${DATA_JSON:-/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/data/Video-R1-data/video_smoke50.json}"

OUT_DIR="${OUT_DIR:-./outputs/grpo_no_vllm_run}"

# HF 缓存（按需改；若全离线可解开下面 HF_HUB_OFFLINE 两行）
export HF_HOME="${HF_HOME:-/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/data/hf_cache}"
# export HF_HUB_OFFLINE=1
# export TRANSFORMERS_OFFLINE=1

# 集群 CUDA module（无 module 时可注释，并手动保证 CUDA_HOME 指向 toolkit）
MODULE_CUDA="${MODULE_CUDA:-CUDA/12.3}"
# =================================

# ---------- 1) Conda ----------
if command -v conda >/dev/null 2>&1; then
  _CONDA_BASE="$(conda info --base 2>/dev/null || true)"
  if [[ -n "${_CONDA_BASE}" && -f "${_CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${_CONDA_BASE}/etc/profile.d/conda.sh"
  elif [[ -f "$(dirname "$(command -v conda)")/../etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "$(dirname "$(command -v conda)")/../etc/profile.d/conda.sh"
  else
    echo "ERROR: conda found but conda.sh missing; run 'conda init bash' or fix PATH." >&2
    exit 1
  fi
else
  echo "ERROR: conda not on PATH." >&2
  exit 1
fi
conda activate "$CONDA_ENV"
_PY_SITE="$CONDA_PREFIX/lib/python$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')/site-packages"

# ---------- 2) 防止 site-packages 污染 ----------
unset PYTHONPATH
export PYTHONNOUSERSITE=1
unset PYTHONHOME
export PYTHONUSERBASE="${PYTHONUSERBASE:-/nonexistent}"

# ---------- 3) 线程 ----------
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

# ---------- 4) HF 缓存 ----------
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_DATASETS_CACHE" "$HUGGINGFACE_HUB_CACHE"

# ---------- 5) CUDA_HOME（DeepSpeed / TRL import 阶段必需，勿省略）----------
export DS_BUILD_OPS="${DS_BUILD_OPS:-0}"
# 若 DeepSpeed import 仍因 CUDA 探测失败，可在外层执行：export DS_SKIP_CUDA_CHECK=1
export DS_SKIP_CUDA_CHECK="${DS_SKIP_CUDA_CHECK:-0}"

if command -v module >/dev/null 2>&1; then
  module purge 2>/dev/null || true
  module load "$MODULE_CUDA" 2>/dev/null || module load CUDA/12.2 2>/dev/null || module load CUDA/12.1 2>/dev/null || true
fi

if [[ -z "${CUDA_HOME:-}" || ! -d "$CUDA_HOME" ]]; then
  export CUDA_HOME="${CUDA_ROOT:-${CUDA_HOME:-}}"
fi
if [[ -z "${CUDA_HOME:-}" || ! -d "$CUDA_HOME" ]] && command -v nvcc >/dev/null 2>&1; then
  _nvcc="$(command -v nvcc)"
  export CUDA_HOME="$(dirname "$(dirname "$_nvcc")")"
fi

export PATH="${CUDA_HOME:-}/bin:${PATH:-}"

if [[ ! -d "${CUDA_HOME:-}" ]]; then
  echo "ERROR: CUDA_HOME is not set or not a directory: '${CUDA_HOME:-}'" >&2
  echo "  Fix: module load CUDA/12.x 或 export CUDA_HOME=/path/to/cuda-toolkit" >&2
  exit 1
fi

# ---------- 6) Conda 内 CUDA 动态库（按集群可注释）----------
unset LD_LIBRARY_PATH
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${_PY_SITE}/nvidia/nvjitlink/lib:${_PY_SITE}/nvidia/cusparse/lib:${_PY_SITE}/nvidia/cublas/lib:${LD_LIBRARY_PATH:-}"

# ---------- 7) 显存 / 编译 ----------
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MAX_JOBS="${MAX_JOBS:-1}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"

# ---------- 8) NCCL（调试时可打开注释）----------
# export NCCL_DEBUG=INFO
# export NCCL_ASYNC_ERROR_HANDLING=1
# export TORCH_DISTRIBUTED_DEBUG=DETAIL
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1

# ---------- 9) 视频解码（需已安装 decord）----------
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-decord}"

# ---------- 10) 进入工程目录 ----------
cd "$WORKDIR"
[[ -f "src/open_r1/grpo.py" ]] || { echo "ERROR: WORKDIR must be src/r1-v (grpo.py not found)." >&2; exit 1; }
[[ -f "local_scripts/zero3_offload.json" ]] || { echo "ERROR: missing local_scripts/zero3_offload.json" >&2; exit 1; }

export MASTER_PORT="${MASTER_PORT:-$(python -c "import socket;s=socket.socket();s.bind(('127.0.0.1',0));print(s.getsockname()[1]);s.close()")}"

mkdir -p "$OUT_DIR"

# ---------- 11) 启动 ----------
# 说明：JSON 仅含 train split，必须 --eval_strategy no。
python -m torch.distributed.run \
  --nproc_per_node="$NPROC" \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --master_port="$MASTER_PORT" \
  src/open_r1/grpo.py \
  --use_vllm False \
  --deepspeed local_scripts/zero3_offload.json \
  --output_dir "$OUT_DIR" \
  --report_to none \
  --eval_strategy no \
  --model_name_or_path "$MODEL_DIR" \
  --dataset_name "$DATA_JSON" \
  --bf16 \
  --per_device_train_batch_size 1 \
  --dataloader_num_workers 4 \
  --gradient_accumulation_steps 1 \
  --learning_rate 1e-6 \
  --lr_scheduler_type cosine \
  --weight_decay 0.01 \
  --max_prompt_length 16384 \
  --max_completion_length 768 \
  --num_generations 8 \
  --min_pixels 3136 \
  --max_pixels 401408 \
  --logging_steps 1 \
  --gradient_checkpointing true \
  --temporal_shuffle true \
  --temporal_keyframe_mask true \
  --len_control true \
  --attn_implementation eager \
  --beta 0.04 \
  --max_grad_norm 5 \
  --save_steps 100 \
  --max_steps 10 \
  2>&1 | tee "${OUT_DIR}/training_log.txt"
