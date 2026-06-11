# Video-R1 / GRPO 奖励函数说明

本文档基于当前仓库中的实现，梳理 **可调用奖励函数**（`src/r1-v/src/open_r1/grpo.py`）以及 **训练器中如何组合、加权并转为优势（advantage）**（`grpo_trainer.py` 与 `vllm_grpo_trainer_modified.py`）。两处训练器在奖励逻辑上保持一致，下文以统一公式描述，必要时注明实现细节。

---

## 1. 总览：数据流

1. **生成**：对每个样本用 `num_generations` 条轨迹采样 completion（视频任务下还可有「帧打乱再生成」「关键帧掩码再生成」等支路）。
2. **逐函数打分**：每个注册奖励函数对 `(prompts, completions)` 及数据集其余字段（如 `solution`、`problem_type`）返回 **与 completion 条数相同长度** 的浮点列表，填入矩阵 `rewards_per_func`，形状为 `(N, K)`，`K = len(reward_funcs)`。
3. **（可选）视频时序增强**：在存在 `video_inputs` 且开启 `temporal_shuffle` / `temporal_keyframe_mask` 时，在 `rewards_per_func` 基础上追加 **shuffle_signal**、**mask_signal** 两列标量信号，得到用于日志与（非 GDPO 时）标量归一化的 `rewards`。
4. **（可选）长度奖励**：在 `len_control=True` 时，对部分 completion 给 **长度列** 与对 `rewards` 的 **+0.2** 加成。
5. **优势**：`use_gdpo_advantage=True`（默认）时，对 **多列奖励矩阵** 按组做 **按列 z-score** 再按权重求和（GDPO 风格）；否则对标量 `rewards` 做经典 GRPO 的组内减均值除标准差。
6. **策略损失**：`per_token_loss` 与上述 `advantages` 及 KL 惩罚项结合（见第 6 节）。

默认脚本参数 `reward_funcs=["accuracy", "format"]`，因此 **`rewards_per_func[:, 0]` 始终对应 accuracy，`[:, 1]` 对应 format**。掩码支路里通过 `__name__ == "accuracy_reward"` 定位 accuracy 列，**若改名或调换顺序需同步修改训练器逻辑**。

---

## 2. 注册表与脚本参数

定义于 `grpo.py`：

| 注册名     | 函数            | 含义 |
|------------|-----------------|------|
| `accuracy` | `accuracy_reward` | 按题型比较 `<answer>` 内抽取结果与标签 |
| `format`   | `format_reward`   | 检查全文是否符合规定 XML 式标签结构 |

`GRPOScriptArguments` 中与奖励相关的字段包括：

- **`reward_funcs`**：字符串列表，从注册表取函数，顺序决定 `rewards_per_func` 的列顺序。
- **`len_control`**（默认 `True`）：是否启用长度相关信号（见第 5 节）。
- **`temporal_shuffle`** / **`temporal_keyframe_mask`**：视频时序相关奖励信号（见第 4 节）；`temporal` 可同时设置二者。
- **`use_gdpo_advantage`**（默认 `True`）：是否用 GDPO 风格多列 z-score 优势。
- **`gdpo_weights`**：逗号分隔浮点，长度须等于 **GDPO 矩阵列数**（见第 5.2 节）；缺省为全 1。
- **`gdpo_batch_normalize`**（默认 `True`）：在加权求和后是否做 **全局 batch** 上的 advantage 再归一化（Liu et al. GDPO 第三步；多卡 all_gather 后算 mean/std）。`False` 时与旧版「仅两步」一致。

环境变量（accuracy 数值题）：

- **`NUMERICAL_REQUIRE_DECIMAL_MATCH`**：默认 `"1"` 表示真值与预测须 **同时带或不带小数点/逗号** 才继续比数值；设为 `"0"` 则只要能解析出数就比较。
- **`DEBUG_MODE`**：为 `"true"` 时打印数值解析错误、并可写 `LOG_PATH` 日志。

---

## 3. `accuracy_reward`（逐样本、与题型相关）

### 3.1 输入约定

- **`completions`**：对话格式，取 `completion[0]["content"]` 作为模型全文。
- **`solution`**：与样本对齐的参考答案字符串（可为含标签的完整串）。
- **`problem_type`**（**必填**，通过 `kwargs` 传入）：与 completion 等长的题型列表；缺失会 `KeyError`，长度不一致会 `ValueError`。

### 3.2 答案抽取

对模型输出与 `solution` 均用同一正则抽取：

- 模式：`<answer>\s*(.*?)\s*</answer>`（`re.DOTALL`）
- 无匹配则抽取结果为空串 `""`。

### 3.3 辅助函数

- **`normalize_number`**：从字符串解析浮点数；支持形如 `3/4` 的分数（分子分母各取第一个数）；否则取 **第一个** 符合 `[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?` 的子串；失败返回 `None`。
- **`wer(reference, hypothesis)`**：以 **词** 为单位的 Levenshtein 编辑距离，并除以 `max(1, len(ref_words))`，得到 **归一化编辑距离**（实现上不是标准 ASR 的 WER 分母形式，但用作 0~1 量级误差率）。
- **`compute_rouge_score`**：`rouge1`、`rouge2`、`rougeL` 的 F-measure 算术平均。

### 3.4 各题型的标量奖励

设抽取后的模型答案为 `output_ans`，标签为 `gt_ans`。

| `problem_type`   | 规则 |
|------------------|------|
| **multiple choice** | 去首尾空白、转大写，取 **首字符** 作为选项字母；二者相等且非空则 `1.0`，否则 `0.0`。 |
| **numerical**    | 若开启小数格式匹配且一边有小数点/逗号另一边没有 → `0.0`。否则解析两数，任一方 `None` → `0.0`；否则 **`round(x,2)` 相等** 则 `1.0`，否则 `0.0`。 |
| **OCR**          | `error_rate = wer(gt_ans, output_ans)`，`reward = 1 - error_rate`，再 **clip 到 [0,1]**。 |
| **free-form**    | `reward = clip(ROUGE 平均 F, 0, 1)`。 |
| **regression**   | 解析两数为 `gt_number`、`out_number`；任一方 `None` → `0.0`。否则相对误差 `rel_diff = (|out-gt|+1e-9)/(|gt|+1e-9)`，clip 到 [0,1] 后 **`reward = 1 - rel_diff`**。 |
| **其它**         | `0.0`。 |

异常时打印错误并将该样本奖励记为 `0.0`。

---

## 4. `format_reward`

- **目标**：鼓励固定两段式结构——先推理块，再答案块，且内容非空（`.` 匹配任意字符）。
- **正则**（`re.fullmatch`，`re.DOTALL`）：

```text
<think>.*?</think>\s*<answer>.*?</answer>
```

- 每个 completion：**完全匹配** 得 `1.0`，否则 `0.0`。

与 `SYSTEM_PROMPT` 中要求的标签一致；训练数据里的题型模板也引导模型把最终答案写在 `<answer>` 内。

---

## 5. 训练器中的组合：视频时序、标量 `rewards`、长度

以下在 **`Qwen2VLGRPOTrainer`** 与 **`Qwen2VLGRPOVLLMTrainerModified`** 中逻辑对齐（`vllm` 版将「关键帧掩码第二次 generate」略提前到进入大块时序逻辑之前，但 **mask 判定与信号写入与 HF 版一致**）。

### 5.1 非视频或无时序开关

- **`rewards = sum_k rewards_per_func[:, k]`**（即 accuracy + format + …）。
- 日志用 `temporal_rewards = 0.5`、`mask_rewards = 0.5` 等占位（仅 metrics，不参与上述求和）。

### 5.2 视频且 `temporal_shuffle` 或 `temporal_keyframe_mask` 为真

记 `temporal_rewards_per_func = rewards_per_func`（克隆，列仍为各注册奖励函数得分）。

额外定义 **按行** 向量 `shuffle_signal`、`mask_signal`（初值全 0），以及 **批次级** 标量 `temporal_rewards`、`mask_rewards`（用于日志）。

#### A. 帧打乱支路（`temporal_shuffle`）

- 对视频另一次生成使用 **`shuffled_num_generations = num_generations // 2`**（与主路不同的采样数）。
- 对打乱顺序视频上的 completion 同样跑 **全部** `reward_funcs`，得到 `shuffled_rewards_per_func`。
- 记 `acc_mean = mean(temporal_rewards_per_func[:, 0])`，`shuffled_acc_mean = mean(shuffled_rewards_per_func[:, 0])`。

若 **`acc_mean >= 0.8 * shuffled_acc_mean`**（顺序视频的准确率不低于打乱视频的 80%）：

- **`temporal_rewards = 1.0`**（标量，整步一个数）；
- 对满足 **`temporal_rewards_per_func[:, 0] > 0.1`** 的行：`shuffle_signal[row] = 0.3`。

否则 **`temporal_rewards = 0.0`**，且 `shuffle_signal` 保持全 0。

若未开 `temporal_shuffle`，则 **`temporal_rewards = 0.0`**，且不读取打乱支路。

直观含义：**鼓励模型利用时序信息**；若打乱后准确率与正常顺序差不多，则不给「时序敏感」信号。

#### B. 关键帧掩码支路（`temporal_keyframe_mask`）

1. 从 prompt 结构中读取 `_keyframe_mask`（由 `vision_process` 等写入），得到与视频 token/帧维对齐的 bool 掩码；全假则跳过。
2. 将 **`masked_video[mask] = 0`**（被掩关键帧位置像素清零），用 **一半** 的 `num_return_sequences`：`masked_num_generations = max(1, num_generations // 2)` 再 **generate**。
3. 仅对 **`accuracy_reward`** 再算分，得到 `masked_acc`；按样本对 `masked_num_generations` 求均值写入 `example["masked_reward"]`，并得到 **`masked_acc_mean`**。

判定（与 shuffle 对称）：

- 若 **`masked_acc_mean >= 0.8 * acc_mean`**：`mask_rewards = 1.0`；且对 **`temporal_rewards_per_func[:, 0] > 0.1`** 的行：`mask_signal[row] = 0.3`。
- 若 `masked_acc_mean` 不可用（失败或未触发）：`mask_rewards = 0.0`。
- 若未开 `temporal_keyframe_mask`：`mask_rewards = 0.5`（中性占位），`mask_signal` 全 0。

环境变量 **`GRPO_SKIP_MASKED_VIDEO_GENERATE`**：为真时跳过第二次生成（省算力、避免卡死），此时通常无 `masked_acc_mean`。

#### C. 本步用于「标量奖励」的 `rewards`（非 GDPO 归一化用）

```text
rewards = temporal_rewards_per_func 按列求和
        + shuffle_signal
        + mask_signal
```

即对每个 completion：**accuracy + format + … + (可选 0.3) + (可选 0.3)**。

---

## 6. 长度控制 `len_control`

在 **`rewards_per_func[:, 0] > 0.1`** 的 completion 上（即 accuracy 略高于阈值，视为「部分对」也纳入长度偏好）：

- 若 **同一步内** 满足条件的下标多于 1 个（`len(selected_indices) > 1`），则对每个这样的下标 `idx`：
  - 若 completion token 数（`completion_mask.sum(1)[idx]`）落在 **`[320, 512]`**：
    - **`length_col[idx] = 0.2`**
    - **`rewards[idx] += 0.2`**

该列 `length_col` 进入 GDPO 矩阵最后一列（若开启 `len_control`）；用于鼓励 **中等长度** 的解答。

---

## 7. 优势（advantage）：GDPO 与经典 GRPO

### 7.1 经典 GRPO（`use_gdpo_advantage=False`）

对 **标量** `rewards`（已含视频时的 shuffle/mask 与长度 +0.2）按 `num_generations` 分组：

- `mean_g`、`std_g` 为组内均值与标准差（实现里 `std` 默认无偏为 False 与 vLLM 块一致，分母为 G）。
- 广播到每条 completion：**`advantages = (rewards - mean_g) / (std_g + 1e-4)`**。

### 7.2 GDPO 风格（默认 `use_gdpo_advantage=True`）

构造矩阵 **`gdpo_mat`**（每行一条 completion，列数记为 `K`）：

- **视频且** 开了 `temporal_shuffle` 或 `temporal_keyframe_mask`：  
  `gdpo_mat = [temporal_rewards_per_func | shuffle_signal | mask_signal]`，若 `len_control` 再 **拼接** `length_col` 一列。
- **否则**：`gdpo_mat = rewards_per_func`；若 `len_control` 再拼接 `length_col`。

**按列、按组**（每组 `g = num_generations` 行）计算 z-score：

\[
z_{i,c} = \frac{r_{i,c} - \mu_c}{\sigma_c + \varepsilon}
\]

其中 \(\mu_c,\sigma_c\) 为该列在该组内的均值与标准差（\(\varepsilon=10^{-4}\)），再展平为 `(N, K)`。

**加权求和**：

\[
A_{\mathrm{pre},\,i} = \sum_c w_c \, z_{i,c}
\]

**Batch 归一（GDPO 第三步，默认 `gdpo_batch_normalize=True`）**：对当前步所有 completion 的 \(A_{\mathrm{pre}}\)（分布式下 all_gather 拼接）计算均值与有偏标准差，再 \(A_i = (A_{\mathrm{pre},i}-\mu)/(\sigma+\varepsilon)\)。`gdpo_batch_normalize=False` 时 \(A_i = A_{\mathrm{pre},i}\)（旧行为）。

---

## 8. 与策略损失、KL 的关系

- 先算 **`per_token_logps`**（当前策略）与参考策略的 **`ref_per_token_logps`**，得到 **token 级 KL**：  
  `x = clamp(ref - policy, -10, 10)`，`per_token_kl = exp(x) - x - 1`。
- **`per_token_loss = -( exp(policy-ref).detach() * advantage - beta * per_token_kl )`**（实现中用 `per_token_logps - per_token_logps.detach()` 保留梯度路径），再对 completion 内 token 按 mask 归一化后 **对 batch 取均值**。

因此 **奖励只通过 `advantages` 进入梯度**；KL 系数为 `GRPOConfig.beta`。

---

## 9. 日志指标（节选）

- **`rewards/{函数名}`**：各奖励函数列在全设备上的均值。
- **`reward`**：标量 `rewards` 的均值。
- **`reward_std`**：按组内 `rewards` 的 std 再聚合。
- **`temporal_rewards`** / **`mask_rewards`**：批次标量 `temporal_rewards`、`mask_rewards` 的聚合。
- **`rewards/shuffle_signal`**、**`rewards/mask_signal`**：`shuffle_signal` / `mask_signal` 的均值。
- **`all_wrong` / `all_correct`**：基于 gathered `rewards` 与阈值（实现中 `<=1` 与 `>=2`）的启发式比例，用于监控整组是否全错/全对。

---

## 10. 其它文件中的「同构」奖励（非 GRPO 训练主路径）

- **`src/generate_cot_vllm.py`** 内嵌的 **`reward_fn`**：题型分支与 `accuracy_reward` 高度一致（多选题、数值、OCR、自由式、回归），用于 CoT 生成脚本中的打分，而非训练器 `reward_funcs`。
- **`src/eval_bench.py`**：评测脚本中另有与抽取/题型相关的评分逻辑，用于基准测试。

若修改 `accuracy_reward` 的规则，建议同步检查上述脚本是否与论文或实验设定一致。

---

## 11. 小结表：单条 completion 的「列」与典型取值

| 列 / 来源 | 典型范围 | 说明 |
|-----------|----------|------|
| accuracy | 0 或 1（OCR/自由式/回归可为连续） | 任务相关 |
| format | 0 或 1 | 结构约束 |
| shuffle_signal | 0 或 0.3 | 仅视频时序块、且满足时序对比条件且该行 acc>0.1 |
| mask_signal | 0 或 0.3 | 仅视频掩码块、且 masked 支路不过弱且该行 acc>0.1 |
| length_col | 0 或 0.2 | `len_control` 且 acc>0.1 且长度 ∈ [320,512] 且同批多条满足 acc 阈值 |

**默认 GDPO 列顺序**（视频 + `len_control`）：  
`accuracy, format, shuffle_signal, mask_signal, length` → **`gdpo_weights` 需 5 个数**（例如全 1 的 `"1,1,1,1,1"`）。

非视频且 `len_control`：`accuracy, format, length` → **3 个数**。

---

*文档生成自仓库源码阅读；若后续改动训练器列顺序或阈值（0.8、0.1、0.3、0.2 等），请以代码为准更新本节。*
