#!/bin/bash
# 消融：关闭 temporal_shuffle，开启 temporal_keyframe_mask（走关键帧掩码 + 第二次 masked generate）
# BMW ip001_bmw；须在 src/r1-v 下 yhbatch。与 shuffle-only 脚本并行保留，勿混用 OUTDIR。
#SBATCH --job-name=grpo-mask-only
#SBATCH -p ip001_bmw
#SBATCH -N 1
#SBATCH -G 3
#SBATCH -o %j.out
#SBATCH -e %j.err
#
set -euo pipefail
export WEBSSH_SERVICE="${WEBSSH_SERVICE:-}"

if [[ -f /APP/u22/ai_x86/toolshs/set-XY-I.sh ]]; then
  # shellcheck source=/dev/null
  source /APP/u22/ai_x86/toolshs/set-XY-I.sh
fi

module purge 2>/dev/null || true
module load CUDA/12.3 2>/dev/null || module load CUDA/12.2 2>/dev/null
export CUDA_HOME="${CUDA_ROOT:-$CUDA_HOME}"
export PATH="$CUDA_HOME/bin:$PATH"
unset LD_LIBRARY_PATH

source "$(dirname "$(which conda)")/../etc/profile.d/conda.sh"
conda activate ljlenv

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
unset PYTHONPATH
unset PYTHONHOME
export TOKENIZERS_PARALLELISM=false

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2}"
NPROC="${NPROC:-3}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/data/hf_cache}"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
mkdir -p "$HF_DATASETS_CACHE" "$HUGGINGFACE_HUB_CACHE"

export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export FORCE_QWENVL_VIDEO_READER=decord
export DECORD_NUM_THREADS=1
export QWEN_VL_VIDEO_DECODE_LOCK_DISABLE=1
# 必须允许第二次 masked generate；勿 export GRPO_SKIP_MASKED_VIDEO_GENERATE=1
unset GRPO_SKIP_MASKED_VIDEO_GENERATE 2>/dev/null || true

DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-local_scripts/zero3.json}"

export OUTDIR="${OUTDIR:-/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/codefile/liujinlong/Video-R1-mask/outputs/grpo_ablation_mask_only_maxstep300}"
export RESUME_CKPT="${RESUME_CKPT:-}"
mkdir -p "$OUTDIR"
LOGFILE="${OUTDIR}/training.log"

RESUME_ARGS=()
if [[ -n "${RESUME_CKPT}" ]]; then
  test -f "${RESUME_CKPT}/trainer_state.json" || { echo "ERROR: 无效 RESUME_CKPT: $RESUME_CKPT（缺少 trainer_state.json）"; exit 1; }
  RESUME_ARGS=(--resume_from_checkpoint "$RESUME_CKPT")
fi

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  R1V_ROOT="$SLURM_SUBMIT_DIR"
  cd "$R1V_ROOT"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  R1V_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
  cd "$R1V_ROOT"
fi

MASTER_PORT="$(python3 -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()" 2>/dev/null || echo "$((20000 + RANDOM % 20000))")"
echo "R1V_ROOT=$R1V_ROOT JOBID=${SLURM_JOB_ID:-na} OUTDIR=$OUTDIR RESUME_CKPT=${RESUME_CKPT:-<cold-start>} shuffle=OFF mask=ON (masked 2nd generate enabled) save_every=30 max_steps=300 NPROC=$NPROC" | tee -a "$LOGFILE"
echo "MASTER_PORT=$MASTER_PORT DEEPSPEED_CONFIG=$DEEPSPEED_CONFIG LOGFILE=$LOGFILE" | tee -a "$LOGFILE"

exec "$CONDA_PREFIX/bin/torchrun" \
  --nproc_per_node="$NPROC" \
  --nnodes=1 --node_rank=0 \
  --master_addr=127.0.0.1 --master_port="$MASTER_PORT" \
  src/open_r1/grpo.py \
  --use_vllm false \
  --deepspeed "$DEEPSPEED_CONFIG" \
  --output_dir "$OUTDIR" \
  "${RESUME_ARGS[@]}" \
  --report_to none \
  --eval_strategy no \
  --logging_steps 30 \
  --model_name_or_path "/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/pretrained/Qwen2.5-VL-7B-COT-SFT" \
  --dataset_name "/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/data/Video-R1-data/Video-R1-260k.json" \
  --bf16 true \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --dataloader_num_workers 6 \
  --learning_rate 1e-6 \
  --lr_scheduler_type cosine \
  --weight_decay 0.01 \
  --max_prompt_length 768 \
  --max_completion_length 768 \
  --num_generations 8 \
  --min_pixels 3136 \
  --max_pixels 401408 \
  --save_strategy steps \
  --save_steps 30 \
  --save_total_limit 12 \
  --max_steps 300 \
  --gradient_checkpointing true \
  --temporal_shuffle false \
  --temporal_keyframe_mask true \
  --len_control true \
  --attn_implementation eager \
  --beta 0.04 \
  --max_grad_norm 5 \
  2>&1 | tee -a "$LOGFILE"
