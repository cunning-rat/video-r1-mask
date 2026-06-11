#!/bin/bash
# Video-R1 多 benchmark 评测：在仓库根目录执行 bash src/eval_bench.sh（jsd 上常为 …/Video-R1-main）
# 需已存在 src/r1-v/Evaluation -> 数据目录软链，及 eval_vsibench.json（见仓库说明）
# 若只想跑部分集：不要改本脚本，在作业里直接调用
#   python -u ./src/eval_bench.py --model_path ... --file_name ... --datasets videomme
# （需集群上的 eval_bench.py 已含 --datasets 参数。）

export PYTHONNOUSERSITE=1
unset PYTHONPATH
unset PYTHONHOME

# 模型与输出文件名（eval_results/eval_<bench>_<file_name>_greedy_output.json）：
#   1) 任意 checkpoint：export EVAL_MODEL_PATH=/path/to/model   EVAL_FILE_NAME=my_run
#   2) SFT-COT 基座：export EVAL_SUITE=sft_cot 〔可选〕export JS_ROOT=... 〔可选〕EVAL_MODEL_PATH 覆盖默认基座路径
#   3) 未设 EVAL_MODEL_PATH 且未设 EVAL_SUITE=sft_cot：默认 BMW 上 mask_final 续评路径（历史兼容）
# 仅跑部分 benchmark：export EVAL_DATASETS=vsibench,mmvu（逗号分隔，见 eval_bench.py）
if [[ -n "${EVAL_MODEL_PATH:-}" ]]; then
  model_paths=( "$EVAL_MODEL_PATH" )
  file_names=( "${EVAL_FILE_NAME:-custom_eval}" )
elif [[ "${EVAL_SUITE:-}" == "sft_cot" ]]; then
  _js="${JS_ROOT:-/XYAIFS00/HDD_POOL/lzu_jsdang/lzu_jsdang_1}"
  model_paths=( "${_js}/pretrained/Qwen2.5-VL-7B-COT-SFT" )
  file_names=( "${EVAL_FILE_NAME:-qwen25vl_7b_cot_sft}" )
else
  model_paths=(
    "/XYFS02/HDD_POOL/lzu_bmwang/lzu_bmwang_1/codefile/liujinlong/Video-R1-mask/outputs/mask_final_20260507"
  )
  file_names=(
    "mask_final_20260507"
  )
fi

# 若 HF 加载失败，把 EVAL_MODEL_PATH 设为含 config.json 的具体目录（SFT 可在 export EVAL_SUITE=sft_cot 同时 export EVAL_MODEL_PATH）。

# 与训练 run_grpo_ip001_bmw_yhbatch.sh 对齐：Qwen-VL 视频解码默认可能走 PyAV，易触发 av 版本问题；训练侧已用 decord
export DECORD_EOF_RETRY_MAX="${DECORD_EOF_RETRY_MAX:-20480}"
export FORCE_QWENVL_VIDEO_READER=decord
export DECORD_NUM_THREADS=1
export QWEN_VL_VIDEO_DECODE_LOCK_DISABLE=1
export TOKENIZERS_PARALLELISM=false

EVAL_PY_EXTRA=()
[[ -n "${EVAL_DATASETS:-}" ]] && EVAL_PY_EXTRA+=(--datasets "$EVAL_DATASETS")

for i in "${!model_paths[@]}"; do
    model="${model_paths[$i]}"
    file_name="${file_names[$i]}"
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python -u ./src/eval_bench.py \
      --model_path "$model" --file_name "$file_name" "${EVAL_PY_EXTRA[@]}"
done
