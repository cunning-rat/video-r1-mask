#!/usr/bin/env bash
# 示例：mask 二次 generate 开启 + 输出统一到 Video-R1-mask/outputs/mask_final_* 
# 每 5 步保存 / 每 5 步汇总日志（与 --logging_steps 一致）；max_steps=300。
# 请在集群上按需修改 CONDA、CUDA、模型与数据路径后执行。
set -euo pipefail

REPO_R1V="${REPO_R1V:-/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/codefile/liujinlong/Video-R1-mask/src/r1-v}"
OUT_ROOT="${OUT_ROOT:-/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/codefile/liujinlong/Video-R1-mask/outputs}"
RUN_TAG="mask_final_$(date +%Y%m%d_%H%M%S)"
export OUTDIR="${OUT_ROOT}/${RUN_TAG}"
mkdir -p "$OUTDIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,6,7}"
export NPROC="${NPROC:-3}"

# 开启 mask 二次 generate（勿默认 1）
export GRPO_SKIP_MASKED_VIDEO_GENERATE=0

cd "$REPO_R1V"

export MASTER_PORT="${MASTER_PORT:-$((20000 + RANDOM % 20000))}"
LOGFILE="${OUTDIR}/training.log"

CONDA_ENV="${CONDA_ENV:-ljlenv}"
nohup bash -lc "
  set -e
  if command -v conda >/dev/null 2>&1; then
    source \"\$(dirname \"\$(which conda)\")/../etc/profile.d/conda.sh\"
    conda activate \"$CONDA_ENV\"
  fi
  cd \"$REPO_R1V\" && \
  export CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES && \
  export GRPO_SKIP_MASKED_VIDEO_GENERATE=0 && \
  export MASTER_PORT=$MASTER_PORT && \
  \"\$CONDA_PREFIX/bin/torchrun\" \
    --nproc_per_node=$NPROC \
    --nnodes=1 --node_rank=0 \
    --master_addr=127.0.0.1 --master_port=\$MASTER_PORT \
    src/open_r1/grpo.py \
    --use_vllm false \
    --deepspeed local_scripts/zero3.json \
    --output_dir \"$OUTDIR\" \
    --report_to none \
    --eval_strategy no \
    --logging_steps 5 \
    --model_name_or_path \"/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/pretrained/Qwen2.5-VL-7B-COT-SFT\" \
    --dataset_name \"/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/data/Video-R1-data/Video-R1-260k.json\" \
    --bf16 true \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 42 \
    --dataloader_num_workers 6 \
    --learning_rate 1e-6 \
    --lr_scheduler_type cosine \
    --weight_decay 0.01 \
    --max_prompt_length 768 \
    --max_completion_length 16 \
    --num_generations 8 \
    --min_pixels 3136 \
    --max_pixels 401408 \
    --save_strategy steps \
    --save_steps 5 \
    --save_total_limit 5 \
    --max_steps 300 \
    --gradient_checkpointing true \
    --temporal true \
    --len_control true \
    --attn_implementation eager \
    --beta 0.04 \
    --max_grad_norm 5
" >> "$LOGFILE" 2>&1 &

echo "PID=$!  OUTDIR=$OUTDIR  LOG=$LOGFILE  MASTER_PORT=$MASTER_PORT"
echo "tail -f \"$LOGFILE\""
