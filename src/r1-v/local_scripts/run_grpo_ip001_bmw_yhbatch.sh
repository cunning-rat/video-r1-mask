#!/bin/bash
# 天河星逸 BMW 分区（ip001_bmw）。新集群 TianheXY-AI + a800x + jsdang 路径请用：run_grpo_a800x_jsdang_yhbatch.sh
#SBATCH --job-name=grpo-shuffle
#SBATCH -p ip001_bmw
#SBATCH -N 1
#SBATCH -G 3
# 以上为 BMW 作业 3 卡：须与下文 NPROC=3、CUDA_VISIBLE_DEVICES=0,1,2 一致；改卡数请三者同步改
#SBATCH -o %j.out
#SBATCH -e %j.err
#
# 天河星逸 A800：GRPO 仅开 temporal_shuffle，关闭 temporal_keyframe_mask（mask 支路）
# yhbatch：须在 src/r1-v 下提交；手册可先 source /APP/u22/ai_x86/toolshs/set-XY-I.sh
#
# 输出目录默认含 shuffle 便于检索：.../outputs/grpo_shuffle_only_maxstep300
# 冷启动：勿设 RESUME_CKPT。续训：export RESUME_CKPT=/path/to/checkpoint-XXX（需含 trainer_state.json）
#
# 使用前：chmod +x；sed -i 's/\r$//' 本文件
# BMW 分区 3 卡：保持 #SBATCH -G 3；若改卡数同步改 NPROC / CUDA_VISIBLE_DEVICES
#
set -euo pipefail
export WEBSSH_SERVICE="${WEBSSH_SERVICE:-}"

# 手册推荐：初始化细粒度环境（若路径不存在可注释掉）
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

# 作业内 GPU 一般为 0,1,...（与 #SBATCH -G 一致）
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
# mask 支路已关闭，跳过第二次 masked generate，节省时间与避免无谓开销
export GRPO_SKIP_MASKED_VIDEO_GENERATE=1

# DeepSpeed：默认与仓库一致 local_scripts/zero3.json。保持 num_generations=8 仍 OOM 时，优先试把 Adam 状态卸到 CPU（略变慢）：
#   export DEEPSPEED_CONFIG=local_scripts/zero3_offload_optimizer_only.json
# 仍不够可用仓库已有 zero3_offload.json（optimizer+param 均 offload，更慢）。加卡（更多 GPU）也能降每卡 ZeRO 分片峰值。
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-local_scripts/zero3.json}"

export OUTDIR="${OUTDIR:-/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/codefile/liujinlong/Video-R1-mask/outputs/grpo_shuffle_only_maxstep300}"
# 默认空：从 --model_name_or_path 冷启动；若续训再 export RESUME_CKPT=.../checkpoint-XXX
export RESUME_CKPT="${RESUME_CKPT:-}"
mkdir -p "$OUTDIR"
LOGFILE="${OUTDIR}/training.log"

RESUME_ARGS=()
if [[ -n "${RESUME_CKPT}" ]]; then
  test -f "${RESUME_CKPT}/trainer_state.json" || { echo "ERROR: 无效 RESUME_CKPT: $RESUME_CKPT（缺少 trainer_state.json）"; exit 1; }
  RESUME_ARGS=(--resume_from_checkpoint "$RESUME_CKPT")
fi

# Slurm 会把脚本拷到 /tmp/slurmd/ 再执行，BASH_SOURCE 会落在临时目录，不能用其推导工程路径。
# 必须在「提交 yhbatch 时的当前目录」下跑：SLURM_SUBMIT_DIR 即 .../src/r1-v
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  R1V_ROOT="$SLURM_SUBMIT_DIR"
  cd "$R1V_ROOT"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  R1V_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
  cd "$R1V_ROOT"
fi

MASTER_PORT="$(python3 -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()" 2>/dev/null || echo "$((20000 + RANDOM % 20000))")"
echo "R1V_ROOT=$R1V_ROOT JOBID=${SLURM_JOB_ID:-na} OUTDIR=$OUTDIR RESUME_CKPT=${RESUME_CKPT:-<cold-start>} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} DEEPSPEED_CONFIG=$DEEPSPEED_CONFIG shuffle=ON mask=OFF save_every=30 max_steps=300 (3-GPU)" | tee -a "$LOGFILE"
echo "MASTER_PORT=$MASTER_PORT LOGFILE=$LOGFILE NPROC=$NPROC (torchrun nproc_per_node=$NPROC)" | tee -a "$LOGFILE"

# 批作业已由 yhbatch 分配 GPU：此处直接 torchrun，勿再套一层 yhrun -G（避免重复申请）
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
  --temporal_shuffle true \
  --temporal_keyframe_mask false \
  --len_control true \
  --attn_implementation eager \
  --beta 0.04 \
  --max_grad_norm 5 \
  2>&1 | tee -a "$LOGFILE"
