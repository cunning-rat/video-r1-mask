# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Video-R1 GRPO / T-GRPO 训练入口（本仓库 ori 增量）。

注册 accuracy / format 等奖励函数，解析时序开关（temporal_shuffle、temporal_keyframe_mask），
构造 Qwen2VLGRPOTrainer 或 vLLM 版 Trainer。掩码支路细节见 trainer/grpo_trainer.py 与 docs/keyframe-mask-algorithm.md。
"""

import os
import re
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional

from datasets import load_dataset
from transformers import TrainerCallback

from trainer import Qwen2VLGRPOTrainer, Qwen2VLGRPOVLLMTrainerModified
from trl import GRPOConfig, ModelConfig, ScriptArguments, TrlParser, get_peft_config

from datasets import Dataset, DatasetDict

from rouge_score import rouge_scorer


class _GrpoTrainDiagCallback(TrainerCallback):
    """Pinpoint hangs between trainer.train() and first training_step."""

    def on_train_begin(self, args, state, control, **kwargs):
        lr = os.environ.get("LOCAL_RANK", "unset")
        print(f"[GRPO] TrainerCallback.on_train_begin (LOCAL_RANK={lr})", flush=True)
        return control


@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format'.
    """

    reward_funcs: list[str] = field(
        default_factory=lambda: ["accuracy", "format"],
        metadata={"help": "List of reward functions. Possible values: 'accuracy', 'format'"},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image"},
    )
    temporal_shuffle: bool = field(
        default=True,
        metadata={
            "help": "T-GRPO shuffle 支路：打乱视频帧顺序后再 generate，与原序 accuracy 对比；"
            "若 acc_mean >= 0.8 * shuffled_acc_mean 则写入 shuffle_signal=0.3。"
        },
    )
    temporal_keyframe_mask: bool = field(
        default=True,
        metadata={
            "help": "关键帧掩码支路：对高运动时间步（mask==1）整帧置零后再 generate，与全帧主路对比；"
            "若 masked_acc_mean >= 0.8 * acc_mean 则写入 mask_signal=0.3。"
            "掩码由 vision_process.compute_keyframe_aux_for_linspace_video 生成。"
        },
    )
    temporal: Optional[bool] = field(
        default=None,
        metadata={
            "help": "Deprecated: if set (true/false), sets both temporal_shuffle and temporal_keyframe_mask to this value."
        },
    )
    len_control: Optional[bool] = field(
        default=True,
        metadata={"help": "whether using length reward"},
    )
    use_gdpo_advantage: bool = field(
        default=True,
        metadata={
            "help": "If true, compute advantages as weighted sum of per-reward group z-scores (GDPO-style). "
            "If false, use classic GRPO scalar normalization on the summed reward."
        },
    )
    gdpo_weights: Optional[str] = field(
        default=None,
        metadata={
            "help": "Comma-separated weights for each column in the GDPO matrix (order: "
            "reward_funcs... then shuffle_signal, mask_signal if video temporal, then length_bonus if len_control). "
            "Example for 2 reward funcs + shuffle + mask + length: '1,1,1,1,1'. Omit or None for all 1.0."
        },
    )
    gdpo_batch_normalize: bool = field(
        default=True,
        metadata={
            "help": "When use_gdpo_advantage=True, apply batch-wise advantage normalization after the "
            "weighted per-column z-scores (Liu et al., GDPO / NVlabs TRL-GDPO): (A - mean(A)) / (std(A)+eps) "
            "with mean/std over all completion rows, all-gathered across ranks. Set False to ablate or match "
            "older two-step behavior."
        },
    )
    sync_modality_per_step: bool = field(
        default=True,
        metadata={
            "help": "DDP: group indices so each step uses the same data_type (image/video) on all ranks. "
            "Avoids temporal/mask vs non-video path skew and NCCL deadlocks on mixed batches. Set false for legacy sampler."
        },
    )


def accuracy_reward(completions, solution, **kwargs):
    
    def extract_answer(text):
        pattern = r'<answer>\s*(.*?)\s*</answer>'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()
        return ""

    _NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

    def normalize_number(num_str: str) -> Optional[float]:
        """
        Parse a number from a possibly noisy string.
        Returns None if no reasonable numeric value is found.
        """
        try:
            if num_str is None:
                return None
            s = str(num_str).strip()
            # handle fractions like "3/4"
            if "/" in s and _NUM_RE.search(s) and len(s.split("/", 1)) == 2:
                a, b = s.split("/", 1)
                ma, mb = _NUM_RE.search(a), _NUM_RE.search(b)
                if ma and mb:
                    denom = float(mb.group(0).replace(",", ""))
                    if denom != 0:
                        return float(ma.group(0).replace(",", "")) / denom
            # otherwise extract the first numeric token
            m = _NUM_RE.search(s.replace(",", ""))
            if not m:
                return None
            return float(m.group(0))
        except Exception as e:
            # Avoid spamming logs; enable with DEBUG_MODE=true if needed
            if os.getenv("DEBUG_MODE") == "true":
                print(f"Error converting '{num_str}' to float: {e}")
            return None

    def wer(reference, hypothesis):
        ref_words = reference.split()
        hyp_words = hypothesis.split()
        m = len(ref_words)
        n = len(hyp_words)
        d = [[0]*(n+1) for _ in range(m+1)]
        for i in range(m+1):
            d[i][0] = i
        for j in range(n+1):
            d[0][j] = j
        for i in range(1, m+1):
            for j in range(1, n+1):
                if ref_words[i-1] == hyp_words[j-1]:
                    d[i][j] = d[i-1][j-1]
                else:
                    d[i][j] = 1 + min(d[i-1][j], d[i][j-1], d[i-1][j-1])
        return d[m][n] / max(1, m)


    def compute_rouge_score(reference, hypothesis, use_stemmer=True):
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=use_stemmer)
        scores = scorer.score(reference, hypothesis)
        average_fmeasure = (scores['rouge1'].fmeasure + scores['rouge2'].fmeasure + scores['rougeL'].fmeasure) / 3
        return average_fmeasure
    

    contents = [completion[0]["content"] for completion in completions]
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    rewards = []

    problem_types = kwargs.get("problem_type", None)
    if problem_types is None:
        raise KeyError("accuracy_reward requires `problem_type` in kwargs.")
    if len(problem_types) != len(contents) or len(solution) != len(contents):
        raise ValueError(
            "accuracy_reward length mismatch: "
            f"len(problem_type)={len(problem_types)}, len(completions)={len(contents)}, len(solution)={len(solution)}"
        )

    for content, sol, question_type in zip(contents, solution, problem_types):
    
        try:
            output_ans = extract_answer(content)
            gt_ans = extract_answer(sol)
            if question_type == "multiple choice":
                def _mc_norm(x: str) -> str:
                    s = (x or "").strip().upper()
                    return s[:1] if s else ""
                reward = 1.0 if _mc_norm(output_ans) == _mc_norm(gt_ans) and _mc_norm(gt_ans) != "" else 0.0
            elif question_type == "numerical":
                gt_has_decimal = ("." in gt_ans) or ("," in gt_ans)
                out_has_decimal = ("." in output_ans) or ("," in output_ans)
                # Default keeps the original strict format check (decimal presence must match).
                # Set NUMERICAL_REQUIRE_DECIMAL_MATCH=0 to compare numeric values whenever parsable.
                require_decimal_match = os.getenv("NUMERICAL_REQUIRE_DECIMAL_MATCH", "1") != "0"
                if require_decimal_match and gt_has_decimal != out_has_decimal:
                    reward = 0.0
                else:
                    gt_number = normalize_number(gt_ans)
                    out_number = normalize_number(output_ans)
                    if gt_number is None or out_number is None:
                        reward = 0.0
                    else:
                        reward = 1.0 if round(gt_number, 2) == round(out_number, 2) else 0.0
            elif question_type == "OCR":
                error_rate = wer(gt_ans, output_ans)
                reward = 1 - error_rate
                reward = max(0.0, min(1.0, reward))
            elif question_type == "free-form":
                score = compute_rouge_score(gt_ans, output_ans)
                reward = max(0.0, min(1.0, score))
            elif question_type == "regression":
                gt_number = normalize_number(gt_ans)
                out_number = normalize_number(output_ans)
                if gt_number is None or out_number is None:
                    reward = 0.0
                else:
                    rel_diff = (abs(out_number - gt_number) + 1e-9) / (abs(gt_number) + 1e-9)
                    rel_diff = min(1.0, max(0.0, rel_diff))
                    reward = 1 - rel_diff
            else:
                reward = 0.0
        except Exception as e:
            print(f"Error in reward_fn for question_type '{question_type}': {e}")
            reward = 0.0
    
        rewards.append(reward)
        
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            # local_rank = int(os.getenv("LOCAL_RANK", 0))
            if log_path:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(f"------------- {current_time} Accuracy reward: {reward} -------------\n")
                    f.write(f"Content: {content}\n")
                    f.write(f"Solution: {sol}\n")
            
    return rewards


def format_reward(completions, **kwargs):
    """Reward function that checks if the completion has a specific format."""
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
    completion_contents = [completion[0]["content"] for completion in completions]
    matches = [re.fullmatch(pattern, content, re.DOTALL) for content in completion_contents]
    return [1.0 if match else 0.0 for match in matches]


reward_funcs_registry = {
    "accuracy": accuracy_reward,
    "format": format_reward,
}

SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
    "process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think><answer> answer here </answer>"
)


def main(script_args, training_args, model_args):
    # Get reward functions
    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]

    if script_args.dataset_name.endswith('.json') or script_args.dataset_name.endswith('.jsonl'):
        dataset =  DatasetDict({"train": Dataset.from_json(script_args.dataset_name)})
    else:
        # Load the dataset
        dataset = load_dataset(script_args.dataset_name, name=script_args.dataset_config)


    # Format into conversation
    def make_conversation(example):
        return {
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": example["problem"]},
            ],
        }

    
    QUESTION_TEMPLATE = (
        "{Question}\n"
        "Please think about this question as if you were a human pondering deeply. "
        "Engage in an internal dialogue using expressions such as 'let me think', 'wait', 'Hmm', 'oh, I see', 'let's break it down', etc, or other natural language thought expressions "
        "It's encouraged to include self-reflection or verification in the reasoning process. "
        "Provide your detailed reasoning between the <think> </think> tags, and then give your final answer between the <answer> </answer> tags."
    )

    TYPE_TEMPLATE = {
        "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
        "numerical": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
        "OCR": " Please transcribe text from the image/video clearly and provide your text answer within the <answer> </answer> tags.",
        "free-form": " Please provide your text answer within the <answer> </answer> tags.",
        "regression": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags."
    }

    def make_conversation_image(example):
        
        return {
            "prompt": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": QUESTION_TEMPLATE.format(Question=example["problem"])},
                    ],
                },
            ],
        }
    
        
    def make_conversation_video(example):
        return {
            "prompt": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video"},
                        {"type": "text", "text": QUESTION_TEMPLATE.format(Question=example["problem"])},
                    ],
                },
            ],
    }
        
    def make_conversation_image_and_video(example):
        if example["problem_type"] == 'multiple choice':
            question = example['problem'] + "Options:\n"
            for op in example["options"]:
                question += op + "\n"
        else:
            question = example['problem']

        
        msg ={
            "prompt": 
               [{
                    "role": "user",
                    "content": [
                        {
                            "type": example['data_type'],
                            # example['data_type']: os.getcwd() + "/Video-R1-data" + example['path'][1:]
                        },
                        {
                            "type": "text",
                            "text": QUESTION_TEMPLATE.format(Question=question) + TYPE_TEMPLATE[example['problem_type']]
                        }
                        ]
                }]
            }
        
        return msg

    
    dataset = dataset.map(make_conversation_image_and_video)

    trainer_cls = Qwen2VLGRPOTrainer if not training_args.use_vllm else Qwen2VLGRPOVLLMTrainerModified
    print("using: ", trainer_cls)

    # Initialize the GRPO trainer
    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        script_args=script_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        peft_config=get_peft_config(model_args),
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
        callbacks=[_GrpoTrainDiagCallback()],
    )

    lr = os.environ.get("LOCAL_RANK", "unset")
    print(f"[GRPO] about to call trainer.train() (LOCAL_RANK={lr})", flush=True)

    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
        trainer.train(resume_from_checkpoint=checkpoint)
    else:
        trainer.train()

    print(f"[GRPO] trainer.train() returned (LOCAL_RANK={lr})", flush=True)

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    if script_args.temporal is not None:
        script_args.temporal_shuffle = script_args.temporal
        script_args.temporal_keyframe_mask = script_args.temporal
    main(script_args, training_args, model_args)
