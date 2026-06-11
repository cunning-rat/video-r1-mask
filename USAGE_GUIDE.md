# Video-R1（ori）使用说明

仓库根：**`Video-R1-main-ori/Video-R1-main`**。在官方 Video-R1 上增加了关键帧元数据与 RL 掩码奖励；**完整总览见 [README3.md](./README3.md)**；**部署服务器优先看 [SERVER_RUN_GUIDE.md](./SERVER_RUN_GUIDE.md)**。

---

## 目录

1. [项目介绍](#项目介绍)
2. [与官方 Video-R1 的差异（本仓库新增能力）](#与官方-video-r1-的差异本仓库新增能力)
3. [环境要求（最小）](#环境要求最小)
4. [安装步骤（与官方一致的部分）](#安装步骤与官方一致的部分)
5. [项目结构（与本仓库对齐）](#项目结构与本仓库对齐)
6. [数据放置与路径约定](#数据放置与路径约定)
7. [训练流程](#训练流程)
8. [评估与推理](#评估与推理)
9. [关键帧组与掩码奖励：实现位置与行为说明](#关键帧组与掩码奖励实现位置与行为说明)
10. [常见问题（代码层面）](#常见问题代码层面)
11. [服务器部署](#服务器部署)

---

## 项目介绍

Video-R1 是一个面向 **视频推理** 的多模态大模型训练框架，典型流程为：

- **SFT 冷启动**：`Video-R1-COT-165k.json`
- **RL（GRPO/T-GRPO）**：`Video-R1-260k.json`

官方仓库入口与论文见：`https://github.com/tulerfeng/Video-R1`

---

## 与官方 Video-R1 的差异（ori）

- **`vision_process.fetch_video`**：返回的视频与官方相同（均匀采样 **n** 帧 + resize）；另写 `_keyframe_groups`、`_keyframe_indices`（`0..n-1`）、`_keyframe_mask`（长度 **n**，部分为 1）到 `video` dict。
- **`grpo_trainer` / `vllm_grpo_trainer_modified`**：temporal + video 时可能走 masked generate；**`acc_mean`**＝全帧主路 accuracy 均值，**`masked_acc_mean`**＝掩码支路 accuracy 均值；当 **`masked_acc_mean >= 0.8 × acc_mean`** 且 accuracy>0.1 时写入 **`mask_signal=0.3`**（与 shuffle 条件独立）。掩码全 0 时不额外 generate。
- **`process_vision_info`**：仍只把 `{"fps": ...}` 放进 `video_kwargs`，不把 `_keyframe_mask` 塞给 processor。

---

## 环境要求（最小）

- **Python**：3.10+（官方 README 推荐 3.11）
- **GPU**：按官方 README（例如 4×H20 96GB 或 5×A100 80GB）执行训练脚本
- **依赖版本**：以官方 README 为准（`trl==0.16.0`、`vllm==0.7.2` 等）

---

## 安装步骤（与官方一致的部分）

```bash
git clone https://github.com/tulerfeng/Video-R1
cd Video-R1

conda create -n video-r1 python=3.11
conda activate video-r1
bash setup.sh

cd src/qwen-vl-utils
pip install -e .[decord]
cd ../..

git lfs install
git clone https://huggingface.co/datasets/Video-R1/Video-R1-data
```

将数据集放到官方要求路径：

- `src/r1-v/Video-R1-data/`

解压：

```bash
python ./src/unzip.py
```

安装官方 README 指定的 `transformers` 版本（按 README 提供的压缩包流程）。

---

## 项目结构（与本仓库对齐）

```
Video-R1-main/   # 仓库根（你本地可能为 .../Video-R1-main-ori/Video-R1-main）
├── README.md
├── setup.sh
├── src/
│   ├── scripts/
│   │   ├── run_sft_video.sh
│   │   ├── run_grpo_video.sh
│   │   └── run_grpo_vllm_qwen25vl.sh
│   ├── unzip.py
│   ├── inference_example.py
│   ├── eval_bench.sh
│   ├── qwen-vl-utils/
│   │   └── src/qwen_vl_utils/vision_process.py   # 关键帧组提取写入 _keyframe_*
│   └── r1-v/
│       ├── src/open_r1/
│       │   ├── sft_video.py
│       │   ├── grpo.py
│       │   └── trainer/
│       │       ├── grpo_trainer.py               # masked reward（非 vLLM）
│       │       └── vllm_grpo_trainer_modified.py # masked reward（vLLM trainer）
│       ├── local_scripts/
│       └── Video-R1-data/                        # 训练数据（官方路径）
```

---

## 数据放置与路径约定

### 官方约定（必须满足）

训练脚本通常在 `src/r1-v` 下运行，并且数据 JSON 中的 `path` 形如：

- `./LLaVA-Video-178K/.../xxx.mp4`

代码侧会用 `os.getcwd() + "/Video-R1-data" + path[1:]` 拼接真实路径。

因此你需要保证：

- 当前工作目录在 `src/r1-v`
- `src/r1-v/Video-R1-data/` 存在（可用软链接指向共享数据目录）

---

## 训练流程

### 1) SFT（冷启动）

```bash
bash ./src/scripts/run_sft_video.sh
```

入口脚本会 `cd src/r1-v` 并调用：

- `src/open_r1/sft_video.py`

### 2) RL（GRPO / T-GRPO）

```bash
bash ./src/scripts/run_grpo_video.sh
```

或 vLLM 加速：

```bash
bash ./src/scripts/run_grpo_vllm_qwen25vl.sh
```

入口：

- `src/open_r1/grpo.py`

> 与原模型对比时脚本超参可保持不变；关键帧与 masked 逻辑在 `vision_process` 与 trainer 内生效。  
> **重要约束**：当前多模态 GRPO 实现要求 **`per_device_train_batch_size=1`**（trainer 会在 batch>1 时直接报错，以避免文本/视频错配导致 silent 训练偏移）。

---

## 评估与推理

### 评估（官方脚本）

```bash
bash ./src/eval_bench.sh
```

### 单样本推理示例

```bash
python ./src/inference_example.py
```

---

## 关键帧与 masked reward（简述）

- 主输入：**与官方相同的 n 帧**（顺序、长度不变）。
- **`_keyframe_mask`**：长度 n；为 1 的时间位在 RL 掩码支路里整帧像素置 0，再算 accuracy / bonus。
- 实现：`vision_process.compute_keyframe_aux_for_linspace_video`（由 `fetch_video` 调用）；trainer 读 `input_copy` 里 video 的 `_keyframe_mask`。
- 代价：多一次 generate，训练更慢属正常。

---

## 常见问题（代码层面）

### 1) `_keyframe_mask` 读不到

检查：

- 是否走了 `process_vision_info(..., return_video_kwargs=True)` → `fetch_video(...)`
- prompt 的 video dict 是否仍保留（deepcopy 后字段是否丢失）

### 2) `masked_reward` 一直是 0 或不触发 bonus

检查：

- `_keyframe_mask` 长度是否与 `video_inputs[0].shape[0]` 一致
- `masked_acc_mean` 是否满足 `>= 0.8 * acc_mean`

### 3) 下游 `mm_processor_kwargs` 报错

确认：**不要把 `_keyframe_mask` 放进 `video_kwargs`**。本仓库已按此约束实现。

---

## 服务器部署

环境与命令模板已集中到 **`SERVER_RUN_GUIDE.md`**（软链、`conda`、`CUDA`、**不用脚本时两段命令**、`torchrun`、常见问题表）。此处不再重复长清单。

---

## 引用（官方论文）

```bibtex
@article{feng2025video,
  title={Video-R1: Reinforcing Video Reasoning in MLLMs},
  author={Feng, Kaituo and Gong, Kaixiong and Li, Bohao and Guo, Zonghao and Wang, Yibing and Peng, Tianshuo and Wang, Benyou and Yue, Xiangyu},
  journal={arXiv preprint arXiv:2503.21776},
  year={2025}
}
```
