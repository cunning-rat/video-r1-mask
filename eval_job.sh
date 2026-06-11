#!/bin/bash
#SBATCH --job-name=eval-mask
#SBATCH -p ip001_bmw
#SBATCH -N 1
#SBATCH -G 1
# 本集群 yhbatch 不允许自定义 #SBATCH --mem；oom_kill 时主要靠减小 EVAL_BATCH_SIZE（见文末 export）
#SBATCH -o %j.eval.out
#SBATCH -e %j.eval.err
#
# Video-R1 评测批作业：在工程根目录提交
#   cd /XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/codefile/liujinlong/Video-R1-mask
#   sed -i 's/\r$//' eval_job.sh && chmod +x eval_job.sh && yhbatch eval_job.sh
#
# 续评默认模型见 src/eval_bench.sh（mask_final_20260507）。可选环境变量（提交前 export）：
#   EVAL_MODEL_PATH=.../checkpoint-300  EVAL_FILE_NAME=mask_final_ckpt300
#   EVAL_DATASETS=vsibench,mmvu        # 只跑未完成的子集
#
# 登录节点提交前若遇 yhbatch Invalid gres：先开启 GPU 细粒度分配，例如：
#   source /APP/u22/ai_x86/toolshs/set-XY-I.sh
# 多卡 TP：改 #SBATCH -G 2，并在 src/eval_bench.sh 里设 CUDA_VISIBLE_DEVICES=0,1
#
set -euo pipefail
export WEBSSH_SERVICE="${WEBSSH_SERVICE:-}"

# 禁止混入 ~/.local 下其它 Python 版本包（否则会加载 python3.11 的 librosa，在 ljlenv/py3.10 里触发 lazy_loader 报错）
export PYTHONNOUSERSITE=1
unset PYTHONPATH
unset PYTHONHOME

if [[ -f /APP/u22/ai_x86/toolshs/set-XY-I.sh ]]; then
  # shellcheck source=/dev/null
  source /APP/u22/ai_x86/toolshs/set-XY-I.sh
fi

source "$(dirname "$(which conda)")/../etc/profile.d/conda.sh"
conda activate ljlenv

# 与 yhbatch 提交时当前目录一致（勿用仅依赖脚本所在路径，Slurm 可能拷到 /tmp）
REPO_DEFAULT="/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/codefile/liujinlong/Video-R1-mask"
cd "${SLURM_SUBMIT_DIR:-$REPO_DEFAULT}"

# Decord 难 EOF 的视频（如部分 VideoMMMU mp4）需更大重试；仍失败会退 torchvision，易挤爆内存 → 务必减小 EVAL_BATCH_SIZE
export DECORD_EOF_RETRY_MAX="${DECORD_EOF_RETRY_MAX:-65536}"
export FORCE_QWENVL_VIDEO_READER=decord
export DECORD_NUM_THREADS=1
export QWEN_VL_VIDEO_DECODE_LOCK_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}"
export EVAL_GPU_MEM_UTIL="${EVAL_GPU_MEM_UTIL:-0.72}"
export EVAL_VLLM_ENFORCE_EAGER="${EVAL_VLLM_ENFORCE_EAGER:-1}"

echo "[eval_job] pwd=$(pwd) JOBID=${SLURM_JOB_ID:-na}" >&2
exec bash src/eval_bench.sh
