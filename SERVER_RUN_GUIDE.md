# 服务器上跑训练（简版）

目标：**少踩坑、能稳定起 job**。详细说明见 `USAGE_GUIDE.md`。

---

## 1. 必须满足

1. **`cd` 到 `…/你的仓库/src/r1-v`** 再跑 `torchrun`（数据路径依赖当前工作目录）。
2. **`Video-R1-data`**、**`pretrained/…`** 在 `r1-v` 下存在（目录或软链）；能读到 `Video-R1-260k.json` 和模型 `config.json`。
3. **`conda activate video-r1`**（不要用错环境）。
4. **`CUDA_VISIBLE_DEVICES` 里卡数 = `--nproc_per_node`**；跑前 **`nvidia-smi`** 看空卡，避免 OOM。

---

## 2. 软链示例（路径按机器改）

```bash
R1V="/你的仓库/src/r1-v"
mkdir -p "$R1V/pretrained"
ln -sfn /共享盘/Video-R1-data "$R1V/Video-R1-data"
ln -sfn /共享盘/你的SFT权重目录 "$R1V/pretrained/你的模型目录名"
cd "$R1V"
test -f ./Video-R1-data/Video-R1-260k.json && test -f ./pretrained/你的模型目录名/config.json && echo OK
```

---

## 3. GRPO：不用脚本，两段命令直接运行

**不**使用 `local_scripts/run_grpo_no_vllm_multigpu.sh` 等一键脚本时：在 **同一终端会话** 里 **先整段执行第一段，再整段执行第二段**。第二段会用到第一段里的 **`$NPROC`、`$MASTER_PORT`、`cd` 后的当前目录**；若新开终端只跑第二段，请把变量改成字面量或重新 export。

按需修改 **`R1V`**、**`HF_HOME`**、**`CUDA_VISIBLE_DEVICES` / `NPROC`**、模型与数据路径。

### 第一段（环境）

```bash
R1V="/你的仓库/src/r1-v"
conda activate video-r1
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export WANDB_DISABLED=true
export WANDB_MODE=disabled

module load CUDA/12.3 2>/dev/null || module load CUDA/12.2 2>/dev/null || true
export CUDA_HOME="${CUDA_ROOT:-$CUDA_HOME}"
export PATH="$CUDA_HOME/bin:$PATH"
unset LD_LIBRARY_PATH

export HF_HOME=/共享盘/hf_cache
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
mkdir -p "$HF_DATASETS_CACHE" "$TRANSFORMERS_CACHE"

export CUDA_VISIBLE_DEVICES=0,1,2,3
export NPROC=4
export MASTER_PORT=$((12000 + RANDOM % 20000))
cd "$R1V"
```

### 第二段（启动训练）

```bash
mkdir -p ./log/run1
torchrun --nproc_per_node=$NPROC --nnodes=1 --node_rank=0 \
  --master_addr=127.0.0.1 --master_port=$MASTER_PORT \
  src/open_r1/grpo.py \
  --output_dir "./log/run1" \
  --model_name_or_path "./pretrained/你的模型目录名" \
  --dataset_name "./Video-R1-data/Video-R1-260k.json" \
  --deepspeed local_scripts/zero3.json \
  --max_prompt_length 16384 --max_completion_length 768 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 1 \
  --learning_rate 1e-6 --lr_scheduler_type cosine --weight_decay 0.01 \
  --bf16 --logging_steps 1 --gradient_checkpointing true \
  --temporal true --len_control true \
  --attn_implementation eager \
  --min_pixels 3136 --max_pixels 401408 --num_train_epochs 1 \
  --save_steps 100 --beta 0.04 --max_grad_norm 5 --save_only_model false \
  --num_generations 4 --report_to none \
  2>&1 | tee ./log/run1/training_log.txt
```

- **`num_generations`**：勿用 `1`（易 nan）。未装 flash-attn 时用 **`eager`**。
- **`tee`** 前已 **`mkdir -p ./log/run1`**。

---

## 4. 常见问题

| 现象 | 处理 |
|------|------|
| CUDA_HOME / nvcc | `module load CUDA` + `export CUDA_HOME=$CUDA_ROOT` |
| CUDA 符号冲突 | `unset LD_LIBRARY_PATH` |
| OOM | 换空卡；`zero3_offload`；减小 `max_pixels`；`gradient_checkpointing` |
| flash_attn 报错 | `--attn_implementation eager` |

本仓库 **ori** 相对官方：视频主输入仍为 **n 帧**；`vision_process` 写 `_keyframe_mask` 供 RL 掩码支路。部署后执行：`grep -R "_keyframe_mask" src/qwen-vl-utils -n` 确认已同步。
