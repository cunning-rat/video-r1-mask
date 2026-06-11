# Video-R1（ori）完整说明 · README3

**仓库根目录**：`Video-R1-main-ori/Video-R1-main`  
**文档定位**：本文件是面向毕业设计 / 论文复现的**总览文档**，整合使用、算法、动机与排障；细节分册见下文「文档导航」。

---

## 文档导航

| 文档 | 适用场景 |
|------|----------|
| **[README.md](./README.md)** | 官方 Video-R1 论文、数据发布、原版训练评测流程 |
| **[USAGE_GUIDE.md](./USAGE_GUIDE.md)** | 本仓库（ori）与官方差异、本地路径约定、快速上手 |
| **[SERVER_RUN_GUIDE.md](./SERVER_RUN_GUIDE.md)** | 集群部署：软链、`conda`、`torchrun` 两段命令、OOM 处理 |
| **[src/r1-v/README.md](./src/r1-v/README.md)** | GRPO / T-GRPO / 掩码支路 / GDPO 的代码级说明 |
| **[docs/实验动机报告.md](./docs/实验动机报告.md)** | 论文「研究背景 / 实验动机 / 假设」成稿参考 |
| **[docs/mask支路实验动机.md](./docs/mask支路实验动机.md)** | 关键帧掩码支路动机与示意图画法 |
| **[docs/keyframe-mask-algorithm.md](./docs/keyframe-mask-algorithm.md)** | `_keyframe_mask` 生成算法与 Trainer 衔接 |
| **[docs/reward.md](./docs/reward.md)** | 奖励、GDPO 优势、KL loss 公式（与代码一致） |

**阅读顺序建议**：README3（总览）→ USAGE_GUIDE（本地跑通）→ SERVER_RUN_GUIDE（上机）→ `src/r1-v/README.md`（改代码 / 消融）→ `docs/`（写论文）。

---

## 1. 项目概述

Video-R1 将 DeepSeek-R1 的**规则可验证奖励 + GRPO** 范式迁移到**图像—视频混合**多模态场景，在 Qwen2.5-VL-7B 上通过 SFT 冷启动与 RL 训练提升视频推理能力。

**本仓库（ori）在官方代码基础上的增量**：

1. **关键帧掩码支路（`temporal_keyframe_mask`）**：在均匀采样 T 帧不变的前提下，基于帧差选出高运动时间步，在 RL 中对 `mask==1` 的帧整帧置零后再 `generate`，与全帧主路对比 accuracy，抑制「只看运动峰值帧」的捷径。
2. **GDPO 式优势估计**：accuracy、format、shuffle/mask signal、length bonus 分列组内 z-score 后加权，默认再做 batch-wise 归一化。
3. **工程约束**：`per_device_train_batch_size=1`、模态同步采样、掩码元数据不进入 `video_kwargs`，保证多卡稳定。

典型流水线：

```text
Qwen2.5-VL-7B
  → SFT（Video-R1-COT-165k）
  → GRPO / T-GRPO（Video-R1-260k）
  → 多基准评测（Video-MME、MVBench、VSI-Bench 等）
```

---

## 2. 与官方 Video-R1 的差异（速查）

| 模块 | 官方行为 | 本仓库（ori） |
|------|----------|---------------|
| `vision_process.fetch_video` | 均匀采样 n 帧 + resize | **相同**；额外写入 `_keyframe_mask`、`_keyframe_groups`、`_keyframe_indices` |
| `process_vision_info` | 返回 `video_kwargs` | **相同**；`_keyframe_mask` **不**放入 `video_kwargs` |
| `grpo_trainer` / `vllm_grpo_trainer_modified` | T-GRPO shuffle 支路 | 增加 **mask 支路**：二次 generate + `mask_signal` |
| `sync_modality_sampler` | — | 每步各 rank 同为 image 或 video，避免 NCCL 死锁 |

**掩码语义（重要）**：`_keyframe_mask[t]==1` 表示「高运动及其邻域」；Trainer 对 **mask==1 的帧做消融（整帧置零）**，不是「只保留关键帧」。详见 [docs/keyframe-mask-algorithm.md](./docs/keyframe-mask-algorithm.md) §4。

---

## 3. 环境安装

与官方一致，参见 [README.md § Set up](./README.md#-set-up)。要点：

```bash
conda create -n video-r1 python=3.11
conda activate video-r1
bash setup.sh

cd src/qwen-vl-utils && pip install -e .[decord] && cd ../..

# 数据放到 src/r1-v/Video-R1-data/
python ./src/unzip.py
```

依赖版本以官方 README 为准（`trl==0.16.0`、`vllm==0.7.2`、指定版本 `transformers` 等）。

---

## 4. 数据与路径约定

### 4.1 训练数据

- RL：`Video-R1-260k.json`
- SFT：`Video-R1-COT-165k.json`
- 放置路径：`src/r1-v/Video-R1-data/`（可用软链）

### 4.2 路径拼接规则

Trainer 将 JSON 中的 `path` 拼为：

```text
os.getcwd() + "/Video-R1-data" + path[1:]
```

因此 **启动训练前必须 `cd` 到 `src/r1-v`**。服务器部署见 [SERVER_RUN_GUIDE.md](./SERVER_RUN_GUIDE.md)。

### 4.3 预训练权重

SFT 模型放在 `src/r1-v/pretrained/<模型目录>/`，需含 `config.json`。

---

## 5. 训练

### 5.1 SFT 冷启动

```bash
bash ./src/scripts/run_sft_video.sh
```

入口：`src/r1-v/src/open_r1/sft_video.py`。

### 5.2 GRPO / T-GRPO

```bash
# 标准多卡（示例脚本）
cd src/r1-v
bash local_scripts/run_grpo_no_vllm_multigpu.sh

# 或仓库根目录官方脚本
bash ./src/scripts/run_grpo_video.sh
```

入口：`src/r1-v/src/open_r1/grpo.py` → `Qwen2VLGRPOTrainer`。

**硬约束**：`per_device_train_batch_size=1`（多模态 batch>1 会导致图文错配）。

### 5.3 时序相关开关

| 参数 | 作用 |
|------|------|
| `--temporal_shuffle true/false` | 帧打乱支路（官方 T-GRPO） |
| `--temporal_keyframe_mask true/false` | 关键帧掩码支路（本仓库增量） |
| `--temporal true/false` | **兼容项**：同时设置上述两者 |
| `--len_control true/false` | 长度奖励（320–512 token，+0.2） |
| `--use_gdpo_advantage` | GDPO 分列优势（默认开） |

### 5.4 消融脚本（`src/r1-v/local_scripts/`）

| 脚本 | 配置意图 |
|------|----------|
| `run_grpo_ip001_bmw_yhbatch.sh` | shuffle-only 等对照 |
| `run_grpo_ablation_mask_only_ip001_bmw.sh` | **仅 mask 支路** |
| `run_grpo_mask_final.sh` | shuffle + mask 全开 |

环境变量：

| 变量 | 作用 |
|------|------|
| `KEYFRAME_MASK_RATIO` | Top-K 比例，默认 `0.25` |
| `KEYFRAME_MASK_RADIUS` | 时间膨胀半径，默认 `1` |
| `GRPO_SKIP_MASKED_VIDEO_GENERATE=1` | 跳过掩码支路第二次 generate（消融算力） |
| `GRPO_LOG_MASK_DEBUG=1` | 打印 `[MASK] masked_acc_mean=...` |

---

## 6. 关键帧掩码支路（概要）

### 6.1 动机（一句话）

模型可能仅凭**运动最剧烈的几帧**就猜对答案；mask 支路故意**抹掉这些高运动帧**，用「抹掉后是否仍能答对」作为训练信号，促使**跨帧、稳健的时序推理**。与 shuffle 支路正交：shuffle 约束**时间顺序**，mask 约束**运动峰值依赖**。详见 [docs/mask支路实验动机.md](./docs/mask支路实验动机.md)。

### 6.2 数据流

```text
视频路径 → fetch_video → linspace 采样 T 帧
         → compute_keyframe_aux_for_linspace_video → 写入 _keyframe_mask
         → resize → processor → 主路 generate

Trainer → 读取 _keyframe_mask → mask==1 帧整帧置 0 → 二次 generate → masked_acc_mean
         → 与 acc_mean 对比 → mask_signal（0 或 0.3）
```

### 6.3 奖励触发条件（与代码一致）

对视频 batch，当 `temporal_keyframe_mask=True` 且掩码有效时：

1. 主路 accuracy 均值记为 `acc_mean`；掩码支路记为 `masked_acc_mean`。
2. 若 **`masked_acc_mean >= 0.8 × acc_mean`** 且该行 `accuracy > 0.1`，写入 **`mask_signal = 0.3`**。
3. 含义：去掉高运动帧后准确率仍接近全帧 → 策略**不过度依赖运动峰** → 给予稀疏 bonus。

Shuffle 支路对称条件：`acc_mean >= 0.8 × shuffled_acc_mean`（原序相对打乱序更稳）。

### 6.4 实现位置

| 文件 | 职责 |
|------|------|
| `src/qwen-vl-utils/.../vision_process.py` | 掩码生成 |
| `src/r1-v/.../grpo_trainer.py` | 非 vLLM 掩码支路 |
| `src/r1-v/.../vllm_grpo_trainer_modified.py` | vLLM 版对齐实现 |
| `src/r1-v/.../sync_modality_sampler.py` | 模态同步采样 |

---

## 7. 奖励与优势（概要）

- **accuracy**：按题型解析 `<answer>` 与标签比对，取值 [0, 1]。
- **format**：输出是否符合 `<think>…</think><answer>…</answer>`。
- **shuffle_signal / mask_signal**：满足 §6.3 阈值时为 0.3，否则 0。
- **length bonus**（`len_control`）：答对且 completion 长度在 [320, 512] 时 +0.2。

默认 **GDPO**：各列组内 z-score → 加权求和 → 全局 batch 归一化。公式与代码索引见 [docs/reward.md](./docs/reward.md)。

**注意**：`reward_funcs` 中 **`accuracy` 须为第一项**（Trainer 用第 0 列作 acc_mean）。

---

## 8. 评估与推理

```bash
# 多基准评测
bash ./src/eval_bench.sh

# 单样本推理
python ./src/inference_example.py
```

评测 JSON 与视频数据放置见 [README.md § Inference & Evaluation](./README.md#-inference--evaluation)。本仓库 `src/r1-v/eval_results/` 含 shuffle-only、mask-final 等命名对照结果。

推理建议：`top_p=0.001`、`temperature=0.01`；帧数可在 `src/qwen-vl-utils` 中调整（训练 16 帧，评测可 32/64）。

---

## 9. 项目结构

```text
Video-R1-main/
├── README.md / README3.md          # 官方说明 / 本总览
├── USAGE_GUIDE.md                  # ori 使用说明
├── SERVER_RUN_GUIDE.md             # 服务器简版
├── docs/                           # 动机、算法、奖励公式
├── setup.sh
└── src/
    ├── scripts/                    # run_sft_video.sh, run_grpo_*.sh
    ├── eval_bench.sh / eval_bench.py
    ├── qwen-vl-utils/
    │   └── src/qwen_vl_utils/vision_process.py   # 掩码生成
    └── r1-v/
        ├── README.md               # GRPO 子工程详解
        ├── local_scripts/          # 消融与集群脚本
        ├── Video-R1-data/          # 训练数据（或软链）
        ├── pretrained/             # SFT 权重（或软链）
        └── src/open_r1/
            ├── grpo.py             # RL 入口
            ├── sft_video.py
            ├── sync_modality_sampler.py
            └── trainer/
                ├── grpo_trainer.py
                └── vllm_grpo_trainer_modified.py
```

---

## 10. 常见问题

### Q1：掩码支路从未触发

- 确认 `ele["video"]` 为**文件路径字符串**（非帧列表）；仅路径分支会写 `_keyframe_mask`。
- 确认走 `process_vision_info(..., return_video_kwargs=True)` → `fetch_video`。
- 训练日志搜 `[MASK_PRE]`、`[MASK] triggered`；可设 `GRPO_LOG_MASK_DEBUG=1`。

### Q2：`mask_signal` 长期为 0

- 检查 `masked_acc_mean >= 0.8 * acc_mean` 是否成立。
- 检查 `_keyframe_mask` 长度是否等于 `video_inputs[0].shape[0]`。

### Q3：多卡 NCCL 死锁

- 保持 `--sync_modality_per_step true`（默认）。
- 时序 / 掩码开启时，各 rank 须走相同分支并参与 `gather_for_metrics`。

### Q4：processor 报 `mm_processor_kwargs` 错

- **不要**把 `_keyframe_mask` 放进 `video_kwargs`；本仓库已按此实现。

### Q5：训练比官方慢

- 掩码支路多一次 `generate`，且 `masked_num_generations = num_generations // 2`；属预期。可用 `GRPO_SKIP_MASKED_VIDEO_GENERATE=1` 做消融。

更多排障见 [src/r1-v/README.md §9](./src/r1-v/README.md#9-日志与诊断排障) 与 [SERVER_RUN_GUIDE.md §4](./SERVER_RUN_GUIDE.md#4-常见问题)。

---

## 11. 论文 / 答辩引用建议

**创新点表述**（可与 [docs/实验动机报告.md](./docs/实验动机报告.md) §6.2 对照）：

1. 在 Video-R1 / T-GRPO 框架下，提出与帧打乱**正交**的运动驱动关键帧掩码支路，不改帧数、不增视觉主干，用二次生成对比构造 `mask_signal`。
2. 将多源奖励纳入 GDPO 式分列优势估计。
3. 提供 shuffle-only / mask-only / full temporal 可复现消融与多卡稳定训练方案。

**引用（官方论文）**：

```bibtex
@article{feng2025video,
  title={Video-R1: Reinforcing Video Reasoning in MLLMs},
  author={Feng, Kaituo and Gong, Kaixiong and Li, Bohao and Guo, Zonghao and Wang, Yibing and Peng, Tianshuo and Wang, Benyou and Yue, Xiangyu},
  journal={arXiv preprint arXiv:2503.21776},
  year={2025}
}
```

---

## 12. 维护说明

修改以下逻辑后，请同步更新对应文档：

| 变更 | 需更新 |
|------|--------|
| `compute_keyframe_aux_for_linspace_video` | `docs/keyframe-mask-algorithm.md`、`src/r1-v/README.md` §4 |
| 奖励 / 优势 / mask 阈值 | `docs/reward.md`、`README3.md` §6–7 |
| 训练脚本 / 路径约定 | `USAGE_GUIDE.md`、`SERVER_RUN_GUIDE.md` |

---

*README3 · 与仓库 `Video-R1-main-ori/Video-R1-main` 代码实现对齐。*
