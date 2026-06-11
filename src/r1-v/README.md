# Video-R1 · GRPO 训练子工程说明（`src/r1-v`）

本目录是 **Video-R1** 仓库中 **强化学习（GRPO / T-GRPO 相关）训练代码** 的根路径。仓库整体介绍、论文链接与数据发布信息见上一级 `**[README.md](../../README.md)`**；**本文档仅面向 `src/r1-v`：目录结构、算法流程、配置项、数据约定与常见问题。**

---

## 1. 本目录在整条流水线中的位置


| 阶段           | 典型脚本 / 位置                                                                       |
| ------------ | ------------------------------------------------------------------------------- |
| 数据与 CoT      | 仓库根目录数据说明、`local_scripts/create_vision_cot_data.py`、`prepare_hf_data.py` 等      |
| **RL（GRPO）** | `**src/open_r1/grpo.py`** + `**src/open_r1/trainer/grpo_trainer.py**`（你当前所在子工程） |
| SFT          | `src/open_r1/sft_video.py` 等                                                    |
| 评测           | `Evaluation/`、`local_scripts/lmms_eval_qwen2vl.sh`                              |


启动训练时 **工作目录应设为 `src/r1-v`**（或等价绝对路径），以便 `**Video-R1-data**` 媒体路径、`local_scripts/zero3*.json` 等相对路径解析正确。

---

## 2. 目录结构（核心文件）

```
src/r1-v/
├── README.md                      # 本文档
├── setup.py                       # open_r1 包安装
├── configs/                       # 分布式 / ZeRO 等 YAML 片段（按需）
├── local_scripts/
│   ├── run_grpo_no_vllm_multigpu.sh   # 多卡 + DeepSpeed ZeRO 启动示例
│   ├── zero3.yaml / zero3_offload.json # DeepSpeed 配置示例
│   └── ...
└── src/open_r1/
    ├── grpo.py                    # GRPO 入口：数据、奖励注册、Trainer 构造、train()
    ├── sft_video.py             # SFT（非 RL）
    └── trainer/
        ├── grpo_trainer.py              # Qwen2VLGRPOTrainer（默认非 vLLM）
        ├── vllm_grpo_trainer_modified.py # vLLM 版 Trainer（--use_vllm True）
        └── __init__.py
```

Python 包路径习惯：在 `src/r1-v` 下执行时，`grpo.py` 通过 `from trainer import ...` 引用同级 `trainer` 包（见脚本内 import 方式）。

---

## 3. 算法与代码思路（简述）

### 3.1 GRPO 在做什么

对每个样本中的 prompt，策略模型 **采样多条 completion**（`num_generations`），用 **奖励函数** 打分；在 **同一 prompt 的多条样本之间** 估计 **相对优势（advantage）**，再乘到策略梯度项上，并加上相对 **参考模型** 的 **KL 惩罚**（系数 `beta`）。实现遵循 Hugging Face **TRL `GRPOConfig`** 与 `**Trainer**` 自定义 `**compute_loss**` 范式。

### 3.2 多模态（Qwen2-VL / Qwen2.5-VL）

- 数据经 `grpo.py` 映射为对话式 `**prompt**`（含 `image` / `video` 占位与用户文本）。
- `**compute_loss**` 内：解析 `**path**` → 拼接 `**Video-R1-data**` 根目录 → `qwen_vl_utils.process_vision_info` → `AutoProcessor` 得到张量 → `**generate**` → 对 **prompt+completion** 算 **逐 token log-prob**，参考模型同样前向算 KL。
- **当前实现约定：图像/视频样本的训练 batch 为 1**（`per_device_train_batch_size=1`），否则会与视频张量和文本扩展不一致。

### 3.3 时序相关扩展（T-GRPO 思路在代码中的体现）

由 `GRPOScriptArguments` 控制（可在命令行或 YAML 覆盖）：


| 参数                           | 含义                                                                                                                                                                                                                                                     |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `**temporal_shuffle`**       | 对视频帧随机打乱后 **再生成** 一路样本；比较 `**temporal_rewards_per_func[:, 0]`**（原顺序）与打乱分支的 accuracy 均值：若 `**acc_mean >= 0.8 * shuffled_acc_mean**` 则 `**temporal_rewards = 1**` 且对 `**>0.1` 的行写入 `shuffle_signal=0.3**`，否则 `**temporal_rewards = 0**`（仅视频 batch 进入该分支） |
| `**temporal_keyframe_mask**` | 启用 **关键帧掩码支路**：在视觉侧 **按掩码整帧清零** 后再采样生成，与 **全帧主路** 的准确率对比，得到 `**mask_rewards` / `mask_signal`**（掩码如何定义见 **第 4 节**）                                                                                                                                      |
| `**temporal`**（兼容）           | 若设置，则同时覆盖上述两个布尔开关                                                                                                                                                                                                                                      |


与 `**shuffle_signal**` 相关的阈值、`mask_signal` 及矩阵拼接逻辑见 `**grpo_trainer.py**` 的 `compute_loss` 视频分支；掩码的生成与置零方式见 **第 4 节**。

**补充**：若 **仅** 开启 `**temporal_keyframe_mask`**、关闭 `**temporal_shuffle**`，`**temporal_rewards` 标量恒为 0**（打乱分支不算分时），`**mask_rewards` / `mask_signal`** 仍照常依赖掩码支路与主路的 accuracy 对比。

### 3.4 GDPO 风格优势（可选）


| 参数                                  | 含义                                                                   |
| ----------------------------------- | -------------------------------------------------------------------- |
| `**use_gdpo_advantage**`（默认 `True`） | 对 **奖励矩阵按列** 在组内（`num_generations`）做 **z-score**，再按列权重求和得到 \(A_{\mathrm{pre}}\) |
| `**gdpo_batch_normalize**`（默认 `True`） | 对 \(A_{\mathrm{pre}}\) 在 **全局 batch**（多卡 all_gather）上做 **再归一化** \((A-\mu)/(\sigma+\varepsilon)\)，与 Liu et al. GDPO 一致；`False` 时跳过 |
| `**gdpo_weights`**                  | 逗号分隔浮点数，长度须等于矩阵列数（含 shuffle/mask 列与可选 length 列）；不传则全 1               |


若 **`use_gdpo_advantage` 为 `False`**，则退回 **经典 GRPO**：先将各奖励 **标量求和**，再在组内减均值除标准差。

### 3.5 奖励函数（`grpo.py`）

- `**accuracy`**：按 `problem_type`（选择题、数值、OCR、自由文本、回归等）解析 `<answer>` 与标签比对。
- `**format**`：检查是否符合 `<think>...</think><answer>...</answer>` 整体格式。

可在 `reward_funcs_registry` 中扩展；`--reward_funcs accuracy format` 为常见组合。

**重要（与时序支路一致）**：`grpo_trainer.py` 里 `**acc_mean`、shuffle 对比、`temporal_rewards_per_func[:, 0]`、长度奖励里的 `rewards_per_func[:, 0]`** 均假定 **第 0 列对应 accuracy**。掩码支路通过函数名查找 `**accuracy_reward`**。若把 `**format` 或其它奖励排在首位**，上述逻辑会与预期不符；请保持 `**accuracy` 在 `reward_funcs` 中为第一项**，或同步改写 Trainer 中的列下标。

### 3.6 参考模型与 DeepSpeed

- **启用 DeepSpeed ZeRO-3**（`is_deepspeed_zero3_enabled()`）：参考模型为 `**from_pretrained` 的第二次完整加载**，与策略网络结构对齐。
- **未启用 ZeRO-3 且无 PEFT**：使用 `**create_reference_model(model)`** 基于当前策略构造参考副本（实现路径与 ZeRO-3 的双 load 不同）。
- **使用 PEFT**：`**ref_model` 为 `None`**，参考分支通过对 **禁用 adapter** 的同一模型前向得到 logprob。
- **参考模型仅推理**：统一使用 `**accelerator.prepare_model(ref_model, evaluation_mode=True)`**（仅当 `ref_model` 非空时），避免对 ref 再走带优化器状态的 DeepSpeed 封装导致 **显存暴涨（如 ZeRO-2 下与策略并排 OOM）**。

### 3.7 注意力实现

`ModelConfig.attn_implementation` 传入 Trainer（如 `flash_attention_2`、`sdpa`、`eager`）。集群缺编译好的 flash-attn 时可改用 `**eager`** 或 `**sdpa**`（示例脚本里曾使用 `eager` 以降低环境依赖）。

---

## 4. 关键帧掩码支路：设计思路与实现（详细）

本节对应 `**--temporal_keyframe_mask**`（及废弃别名 `**--temporal**` 同步开启）时的行为，代码主要分布在：


| 位置                                                      | 作用                                                                                                      |
| ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `**src/qwen-vl-utils/.../vision_process.py**`           | 读视频后 **就地** 写入 `_keyframe_mask`（及 `_keyframe_groups`、`_keyframe_indices` 辅助调试）                          |
| `**src/open_r1/trainer/grpo_trainer.py`**               | `compute_loss`：**读取掩码 → 构造弱化视觉输入 → 二次 generate → 仅算 accuracy → 与主路对比 → `mask_signal` / `mask_rewards`** |
| `**src/open_r1/trainer/vllm_grpo_trainer_modified.py**` | 与上逻辑对齐的 vLLM 版 Trainer                                                                                  |


---

### 4.1 设计动机（与帧打乱支路的关系）

- `**temporal_shuffle**`：打乱时间顺序，检验模型是否依赖 **正确的时序结构**。
- `**temporal_keyframe_mask`**：在 **保留采样帧数 T 不变** 的前提下，构造一路 **「去掉部分时间步上的视觉信息」** 的输入，检验模型是否 **仅依赖最容易的那几帧（高运动、变化显著）** 才能答对。

直觉上：若 **去掉这些帧后** 准确率仍接近 **全帧主路**，说明策略不只「盯运动峰值」；若大幅下滑，则奖励侧可通过 `**mask_rewards` / `mask_signal`** 把这种差异编码进训练信号（与 T-GRPO / 时序建模论文叙事一致）。

---

### 4.2 掩码在数据管线里如何产生（`vision_process.fetch_video`）

**前提**：仅当 `**ele["video"]` 为文件路径字符串**（本仓库数据管线通过 `**path`** 写入的常见情况）时，`fetch_video` 会读解码视频并写入 `**_keyframe_mask**`。若 `**video` 字段为帧列表等非字符串形式**（另一分支），**不会** 计算或写入该掩码，RL 掩码支路通常 **无法触发**。

视频路径进入 `fetch_video` 后，先用 **decord / torchvision** 读出张量 `**video`**，形状 `**(T, C, H, W)**`（与官方 Qwen-VL 采样帧数一致；**不改变 T**），在 **resize 到模型约定分辨率之前** 调用：

`**compute_keyframe_aux_for_linspace_video(video, num_groups=4)`**

（注意：`fetch_video` 传入的 `**num_groups` 在当前函数体内未参与计算**，掩码仅由帧差 Top-K 与半径膨胀决定，该参数可视为接口占位。）

算法概要（实现与注释见该函数）：

1. **运动得分**：将每帧转灰度并缩小到 `**32×32`**，计算相邻帧差的平方均值，得到长度 `**T**` 的 `**diff_full**`（首帧补 0）。
2. **Top-K 关键时间步**：
  K = \mathrm{round}(\texttt{KEYFRAMEMASKRATIO} \times T)，默认比例 `**KEYFRAME_MASK_RATIO=0.25`**，且 `**K ∈ [1, T]**`。  
   在 `**diff_full**` 上取 **Top-K** 的下标作为「高运动」候选；若全程几乎无运动（和为 0），则退化为 **中间帧** `\lfloor T/2\rfloor`，保证掩码 **至少有一处为 1**。
3. **时间膨胀**：对每个选中下标，向左右扩展 `**KEYFRAME_MASK_RADIUS`**（默认 `**1**`），合并到集合 `**key_set**`，避免选帧过于稀疏。
4. **写出列表**：
  `**mask_list[i] = 1`** 若 i \in \texttt{keyset}，否则 `**0**`。长度 `**T**`，与当前 linspace 采样后的帧索引一一对应。

随后 `**fetch_video**` 把下列字段写回 **视频占位** 所在的 `**ele`（content dict）**：

- `**ele["_keyframe_mask"]`**：`list[int]`，元素为 **0/1**（见上）。
- `**ele["_keyframe_groups"]`**：将 `**key_set**` 连成若干 **连续时间索引段**，便于调试或可视化。
- `**ele["_keyframe_indices"]`**：当前实现固定为 `**list(range(T))**`（与采样后帧下标 0…T−1 对齐），预留字段。

**环境变量（无需改代码即可调参）**


| 变量                     | 默认     | 含义                       |
| ---------------------- | ------ | ------------------------ |
| `KEYFRAME_MASK_RATIO`  | `0.25` | 近似「关键时间步」占比（通过 Top-K 体现） |
| `KEYFRAME_MASK_RADIUS` | `1`    | 关键下标左右膨胀半径               |


---

### 4.3 语义说明：`_keyframe_mask[i] == 1` 表示什么？

在当前实现中：

- `**1`**：该时间步被判定为 **高运动 / 显著变化邻域内的「关键时间步」**（由帧差 Top-K + 膨胀得到）。
- `**0`**：其余时间步。

这与 Trainer 中的操作 **配套使用**（见下一小节）：**对 `mask==1` 的时间步做整帧清零**。  
因此支路的含义是 **「消融」这些最显眼的运动帧」**，而非「只保留关键帧、抹掉背景帧」。若论文或文案需要「抹除非关键帧」的叙述，需在代码中 **对掩码取反** 后再置零（当前仓库 **未** 做取反）。

---

### 4.4 Trainer 内如何实现掩码支路（`Qwen2VLGRPOTrainer.compute_loss`）

#### （1）读取掩码

- 先从 `**inputs[0]["prompt"]`** 深拷贝得到 `**input_copy**`，写入解析后的 `**path**`，再调用 `**process_vision_info(input_copy, ...)**`；`**fetch_video` 在解码视频时把 `_keyframe_mask` 写在对应 video 的 content dict 上**，因此 `**input_copy` 中已带有掩码**。
- `**_keyframe_mask_from_prompt(conversation)`** 遍历 `**_iter_prompt_content_dicts**` 所见的 **content 子字典**，返回第一个含 `**_keyframe_mask`** 的字段（与 `**fetch_video` 写入位置**一致）。

#### （2）触发条件与安全跳过

同时满足时才进入掩码支路：

- 配置 `**self.temporal_keyframe_mask == True`**；
- 当前 batch 存在 `**video_inputs**`；
- `**keyframe_mask` 非空**；
- `**len(keyframe_mask) == video_inputs[0].shape[0]`**（与时间维 `**T**` 一致）；
- 掩码 **不全为 0**（`mask_tensor.any()`）。  
若全 0，则与主路等价，**跳过**冗余的第二次 `generate`。

#### （3）构造弱化视频并重跑 processor + generate

```text
masked_video = video_inputs[0].clone()
masked_video[mask_tensor] = 0    # 对 mask==1 的时间步：整帧 (C,H,W) 置零
```

即用 `**torch.bool**` 形式的 `**mask_tensor**` 在 **第 0 维（时间维）** 索引，**将该时间步整帧像素清零**（代码注释：**关键帧位像素置 0**）。

随后：

- 用 `**masked_video_inputs = [masked_video]`** 再走 `**processing_class**`（文本复制自 `**prompts_text**`，图像分支沿用 `**image_inputs**`），得到 `**masked_prompt_inputs**`；
- 同样调用 `**_ensure_visual_kwargs_consistent**`，避免 Qwen2.5-VL `**grid_thw` / nums** 不一致导致崩溃；
- `**masked_num_generations = max(1, num_generations // 2)`**：掩码支路 **减半采样条数**，平衡算力；
- `**model.generate(..., generation_config=masked_generation_config)`** 得到 `**masked_completion_ids**`，解码为 `**masked_completions**`。

#### （4）奖励：仅使用 accuracy

- 在 `**reward_funcs**` 中查找 `**__name__ == "accuracy_reward"**` 的 `**acc_idx**`；找不到则 `**acc_idx = 0**`。
- 只对掩码支路的 completions 调用 `**reward_funcs[acc_idx]**`，得到 `**masked_acc**`，再按 `**masked_num_generations**` 聚合成 `**per_example_masked_acc**`、`**masked_acc_mean**`。
- 副作用：把 `**masked_reward**` 写回 `**inputs**` 中对应 example，便于日志或后续扩展。

#### （5）与主路对比 → `mask_rewards` 与 `mask_signal`

主路在视频时序块内用 `**temporal_rewards_per_func[:, 0].mean()**` 作为 `**acc_mean**`（**代码假定第 0 列为 accuracy**，见 §3.5）。

- 若 `**masked_acc_mean >= 0.8 * acc_mean`**：认为 **去掉高运动帧后仍足够准**，置 `**mask_rewards = 1.0`**；并对 `**temporal_rewards_per_func[:, 0] > 0.1**` 的行写入 `**mask_signal[row] = 0.3**`（稀疏 bonus，与 shuffle 支路 `**shuffle_signal**` 形式对称）。
- 否则 `**mask_rewards = 0.0**`。
- 若掩码支路未算出 `**masked_acc_mean**`（异常或未触发），`**mask_rewards = 0.0**`。

#### （6）写入增广奖励矩阵与 GDPO

在 `**video_inputs` 且开启 `temporal_shuffle` 或 `temporal_keyframe_mask**` 时：

- `**rewards_aug = cat([temporal_rewards_per_func, shuffle_signal, mask_signal], dim=1)**`，再 `**sum` 成标量 `rewards**`（用于部分日志与经典分支）。
- `**use_gdpo_advantage=True**` 时，`**gdpo_mat**` 同样包含 `**shuffle_signal`、`mask_signal**`（以及可选 `**length_col**`），做 **按列组内 z-score + 列权重求和** 得到 \(A_{\mathrm{pre}}\)；若 `**gdpo_batch_normalize=True**`（默认），再对 \(A_{\mathrm{pre}}\) 做 **全局 batch 再归一化** 得到最终 advantage。

#### （7）分布式注意点

- `**mask_signal` 与 `shuffle_signal`** 在与 `**rewards_per_func**` 相同的行数上 **预分配为全零**，即使某步未走掩码逻辑也保持 **张量形状一致**。
- 开启时序相关开关时，各 rank **统一** 调用 `**gather_for_metrics`** 记录 `**mask_signal`、`mask_rewards**` 等，避免 **部分 rank 不参与集合通信** 导致 **NCCL 死锁**。

#### （8）调试日志

- 首次进入 `**compute_loss`** 且开启 `**temporal_keyframe_mask**` 时，主进程可打印 `**[MASK_PRE]**`（掩码是否存在、非零比例、`qwen_vl_utils` 路径等）。
- 首次触发掩码 generate 时打印 `**[MASK] triggered: mask_sum=...**`。
- 首次对比准确率时打印 `**[MASK] masked_acc_mean=... acc_mean=...**`。

---

### 4.5 与 `grpo.py` 参数的关系

- `**GRPOScriptArguments.temporal_keyframe_mask**`：命令行 `**--temporal_keyframe_mask true/false**`。
- 若设置 `**--temporal**`，脚本会将 `**temporal_shuffle**` 与 `**temporal_keyframe_mask**` 设为同一布尔值。

---

## 5. 数据与媒体路径

### 5.1 样本字段（与当前 `grpo.py` / Trainer 一致）

训练集经 `**make_conversation_image_and_video**` 映射后，在原始字段基础上包含 `**prompt**`。常见需保留的字段：

- `**prompt**`：对话列表（含模态占位与文本）
- `**data_type**`：`"image"` 或 `"video"`
- `**path**`：相对于 `**Video-R1-data**` 根的路径（支持历史格式：前导 `/` 表示根内相对路径）
- `**problem`、`problem_type`、`solution**`：供模板与 `**accuracy_reward**` 使用（`**accuracy_reward` 强制要求 `problem_type` 存在于 kwargs**）
- `**options`**：**选择题**（`problem_type == 'multiple choice'`）时用于拼接选项列表；缺失将报错

### 5.2 `Video-R1-data` 目录

Trainer 将媒体解析为：

`os.path.abspath(os.path.join(os.getcwd(), "Video-R1-data", …))`

因此需在 `**src/r1-v` 当前工作目录** 下提供 `**Video-R1-data`**（实体目录或指向真实数据根的 **符号链接**）。路径穿越会被拒绝。

### 5.3 JSON / JSONL

`--dataset_name` 指向 `**.json` 或 `.jsonl`** 时，`grpo.py` 使用 `**DatasetDict({"train": Dataset.from_json(script_args.dataset_name)})**`：**只会生成名为 `train` 的 split**。因此需满足：

- `**--dataset_train_split train`**（或与 YAML 中一致）；
- 若无可用的验证集 split，请将 `**--eval_strategy no**`，否则 Trainer 会索取不存在的 `**dataset_test_split**`。

**说明**：`.jsonl` 同样走 `**Dataset.from_json`**，是否可读取决于本机 `**datasets**` 版本对 JSON Lines 的支持；若报错，可改为标准 JSON 数组文件，或使用 `**load_dataset("json", data_files=...)**` 等方式另行构造 `**DatasetDict**` 再接当前 map 逻辑。

---

## 6. 环境依赖（要点）

- **Python**：与仓库要求一致（参见根目录 README 的安装说明）。
- **PyTorch + CUDA**：与集群驱动匹配。
- `**CUDA_HOME`**：**DeepSpeed / 部分 CUDA 扩展导入时经常需要**；若 import 失败，请 `module load CUDA` 或手动 `export CUDA_HOME`（示例见 `local_scripts/run_grpo_no_vllm_multigpu.sh`）。
- **视频解码**：`FORCE_QWENVL_VIDEO_READER=decord`（需安装 **decord**）。
- **可选**：`flash-attn`（与 `attn_implementation` 一致时再启用）。

建议在专用 conda 环境中安装本目录包：

```bash
cd /path/to/Video-R1-main/src/r1-v
pip install -e .
```

（具体依赖以根目录与子项目说明为准。）

---

## 7. 如何启动训练

### 7.1 推荐：示例 Shell（多卡 + ZeRO）

编辑 `**local_scripts/run_grpo_no_vllm_multigpu.sh**` 中的 `**WORKDIR`、`MODEL_DIR`、`DATA_JSON`、`OUT_DIR`、`CUDA_VISIBLE_DEVICES`、`NPROC**`，然后在 `**src/r1-v**` 下执行：

```bash
bash local_scripts/run_grpo_no_vllm_multigpu.sh
```

日志可通过脚本内的 `**tee**` 写入 `**${OUT_DIR}/training_log.txt**`。

若 **不用脚本**、希望 **两段命令** 在同一终端里先后粘贴执行（环境一段、`torchrun` 一段），见仓库根目录 **`SERVER_RUN_GUIDE.md` 第 3 节**。

### 7.2 最小手工命令形态（示意）

在 `**src/r1-v**` 下：

```bash
python -m torch.distributed.run \
  --nproc_per_node=2 \
  --nnodes=1 \
  --node_rank=0 \
  --master_addr=127.0.0.1 \
  --master_port=<PORT> \
  src/open_r1/grpo.py \
  --use_vllm False \
  --deepspeed local_scripts/zero3_offload.json \
  --output_dir ./outputs/grpo_run \
  --report_to none \
  --eval_strategy no \
  --model_name_or_path <MODEL_PATH_OR_HF_ID> \
  --dataset_name <train.json_or_jsonl> \
  --bf16 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --max_prompt_length 16384 \
  --max_completion_length 768 \
  --num_generations 8 \
  --logging_steps 1 \
  --gradient_checkpointing true \
  --beta 0.04 \
  ...
```

参数由 `**TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))**` 解析；部分在 YAML、部分在命令行均可覆盖。

### 7.3 vLLM 路径

设置 `**--use_vllm True**` 时使用 `**Qwen2VLGRPOVLLMTrainerModified**`（见 `grpo.py`）。需本机/集群已正确安装并与当前模型兼容的 **vLLM**。

---

## 8. 常用训练超参（`GRPOConfig` / 脚本）


| 项                                                  | 说明                |
| -------------------------------------------------- | ----------------- |
| `num_generations`                                  | 每组采样条数 G          |
| `max_completion_length`                            | 生成最大新 token 数     |
| `max_prompt_length`                                | prompt 截断长度       |
| `beta`                                             | KL 系数             |
| `learning_rate`、`lr_scheduler_type`、`weight_decay` | 优化器与调度            |
| `gradient_checkpointing`                           | 降显存               |
| `deepspeed`                                        | DeepSpeed JSON 路径 |
| `resume_from_checkpoint`                           | 断点续训              |


脚本专有：`max_pixels` / `min_pixels`、`temporal_shuffle`、`temporal_keyframe_mask`、`len_control`、`use_gdpo_advantage`、`gdpo_batch_normalize`、`gdpo_weights`。

---

## 9. 日志与诊断（排障）

初始化阶段 Trainer 会打印 `**[GRPO init] ...`** 里程碑；`grpo.py` 可在调用 `**trainer.train()**` 前后打印 rank 信息；`**Qwen2VLGRPOTrainer**` 可打印 `**[GRPO train] entering/returned super().train()**`、首次 `**training_step` / `compute_loss**` 提示。

**若长时间停在 `trainer.train()` 内、`on_train_begin` 之前**：常见于 **DeepSpeed ZeRO-3 / offload 初始化或首步极慢**；可对比单卡、`zero3` 无 offload、检查 NFS I/O 与 `CUDA_HOME`。

**若多卡死锁**：避免部分 rank 进入 `**gather_for_metrics`** 而其它 rank 未进入；时序分支已对 `**shuffle_signal` / `mask_signal**` 等做 **各 rank 形状一致 + 统一集合通信** 的处理。

**切勿对训练进程 `Ctrl+Z`**：进程会变为停止态（`T`），表现为不占 GPU。

---

## 10. 延伸阅读

- 项目总览与引用：**[仓库根目录 README](../../README.md)**  
- 论文：**Video-R1**（NeurIPS 2025）— arXiv 链接见根 README  
- GRPO 原始脉络：**DeepSeekMath**（GRPO）与 TRL 文档中的 **GRPOTrainer** 说明

---

## 11. 许可证

本目录代码继承上游 **Apache 2.0** 等声明（见各文件头注释）；对外分发时请保留原有版权声明。