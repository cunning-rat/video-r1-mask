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

import os
import textwrap
import time
from contextlib import nullcontext
from collections import defaultdict
from typing import Any, Callable, Iterator, Optional, Union
import random

import torch
import torch.utils.data
import transformers
from datasets import Dataset, IterableDataset
from packaging import version
from transformers import (
    AriaForConditionalGeneration,
    AriaProcessor,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.utils import is_peft_available

from trl.data_utils import apply_chat_template, is_conversational, maybe_apply_chat_template
from trl.models import create_reference_model, unwrap_model_for_generation
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import generate_model_card, get_comet_experiment_url

from qwen_vl_utils import process_vision_info

import copy


if is_peft_available():
    from peft import PeftConfig, get_peft_model

if is_wandb_available():
    import wandb
    

# What we call a reward function is a callable that takes a list of prompts and completions and returns a list of
# rewards. When it's a string, it's a model ID, so it's loaded as a pretrained model.
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


def _module_has_zero3_partitioned_params(module: torch.nn.Module) -> bool:
    """GatheredParameters is only valid for ZeRO-3-partitioned tensors; a plain second copy of the policy is not."""
    return any(getattr(p, "ds_tensor", None) is not None for p in module.parameters())


def _grpo_init_log(msg: str) -> None:
    """One milestone line on local rank 0 only (torchrun sets LOCAL_RANK)."""
    if os.environ.get("LOCAL_RANK", "0") != "0":
        return
    print(f"[GRPO init] {msg}", flush=True)


def _grpo_trace_first_loss(call_i: int, msg: str) -> None:
    """All ranks, first compute_loss only — pin down NCCL/DS hangs (policy vs ref vs metrics vs backward)."""
    if call_i != 0:
        return
    lr = os.environ.get("LOCAL_RANK", "?")
    print(f"[GRPO trace][rk{lr}][t={time.monotonic():.1f}s] {msg}", flush=True)


def _dist_all_gather_cat(x: torch.Tensor) -> torch.Tensor:
    """Prefer DeepSpeed comm gather when training under DS (torch.distributed.all_gather can deadlock here)."""
    x = x.detach().float().contiguous()
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return x
    ws = torch.distributed.get_world_size()
    if ws <= 1:
        return x
    parts = [torch.empty_like(x) for _ in range(ws)]
    try:
        import deepspeed

        if getattr(deepspeed, "comm", None) is not None and deepspeed.comm.is_initialized():
            deepspeed.comm.all_gather(parts, x)
            return torch.cat(parts, dim=0)
    except Exception:
        pass
    torch.distributed.all_gather(parts, x)
    return torch.cat(parts, dim=0)


def _gather_metrics_1d_fp32(accelerator, t: torch.Tensor) -> torch.Tensor:
    del accelerator
    return _dist_all_gather_cat(t.reshape(-1))


def _gather_metrics_2d_fp32(accelerator, m: torch.Tensor) -> torch.Tensor:
    del accelerator
    return _dist_all_gather_cat(m)


def _peft_disable_adapters_context(model: torch.nn.Module):
    """PEFT exposes disable_adapters (preferred) or disable_adapter; full finetune has neither."""
    if hasattr(model, "disable_adapters"):
        return model.disable_adapters()
    if hasattr(model, "disable_adapter"):
        return model.disable_adapter()
    return nullcontext()


def _iter_prompt_content_dicts(conversation: list) -> Iterator[dict]:
    """Yield every dict in user/assistant message `content` lists (chat template structure)."""
    for msg in conversation or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for ele in content:
            if isinstance(ele, dict):
                yield ele


def _place_resolved_media_path(conversation: list, data_type: str, resolved_path: str) -> bool:
    """Attach filesystem path to the first matching image/video placeholder (any message, any index)."""
    for ele in _iter_prompt_content_dicts(conversation):
        if data_type == "video" and ele.get("type") == "video":
            ele["video"] = resolved_path
            return True
        if data_type == "image" and ele.get("type") == "image":
            ele["image"] = resolved_path
            return True
    return False


def _keyframe_mask_from_prompt(conversation: list) -> Any:
    """从 prompt 的 content dict 读取 `_keyframe_mask`（由 vision_process.fetch_video 就地写入）。

    遍历 user/assistant 消息中所有 content 子字典，返回第一个含 `_keyframe_mask` 的字段。
    掩码长度须与 video_inputs 时间维 T 一致，供 GRPO 掩码支路整帧消融使用。
    """
    for ele in _iter_prompt_content_dicts(conversation):
        if "_keyframe_mask" in ele:
            return ele.get("_keyframe_mask")
    return None


def _clone_tensor_kwargs(kwargs: dict) -> dict:
    """DeepSpeed + ref forward must not receive `generate()` outputs as inference tensors; clone breaks the tag."""
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}


def _gdpo_weighted_advantage(
    reward_matrix: torch.Tensor,
    num_generations: int,
    weights: Optional[torch.Tensor],
    eps: float = 1e-4,
) -> torch.Tensor:
    """Per-column group z-score, then weighted sum along columns (GDPO-style signal for advantages)."""
    n, k = reward_matrix.shape
    g = num_generations
    if n % g != 0:
        raise ValueError(f"GDPO: n={n} not divisible by num_generations={g}")
    rm = reward_matrix.view(-1, g, k)
    mean = rm.mean(dim=1, keepdim=True)
    std = rm.std(dim=1, unbiased=False, keepdim=True).clamp_min(eps)
    z = ((rm - mean) / std).view(n, k)
    if weights is None:
        w = torch.ones(k, device=reward_matrix.device, dtype=reward_matrix.dtype)
    else:
        w = weights.to(device=reward_matrix.device, dtype=reward_matrix.dtype)
        if w.numel() != k:
            raise ValueError(f"GDPO: len(weights)={w.numel()} != K={k}")
    return (z * w.unsqueeze(0)).sum(dim=1)


def _parse_gdpo_weights(s: Optional[str], k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if not s:
        return torch.ones(k, device=device, dtype=dtype)
    parts = [float(x.strip()) for x in s.split(",") if x.strip() != ""]
    if len(parts) != k:
        raise ValueError(f"gdpo_weights: expected {k} comma-separated floats, got {len(parts)} ({s!r})")
    return torch.tensor(parts, device=device, dtype=dtype)


def _gdpo_batch_normalize_advantages(
    pre_bn: torch.Tensor, accelerator, eps: float = 1e-4
) -> torch.Tensor:
    """GDPO step-3 (Liu et al. 2026 / NVlabs TRL-GDPO): normalize combined advantages over the global batch.

    Computes scalar mean and (population) std over all completion rows, with values all-gathered
    across distributed processes so every rank applies the same normalization to its local slice.
    """
    flat = pre_bn.reshape(-1).to(dtype=torch.float32)
    gathered = _gather_metrics_1d_fp32(accelerator, flat)
    m = gathered.mean()
    s = gathered.std(unbiased=False).clamp_min(eps)
    return ((pre_bn.to(dtype=torch.float32) - m) / s).to(dtype=pre_bn.dtype)


def _resolve_pretrained_id(model_id: str) -> tuple[str, bool]:
    """Resolve a filesystem checkpoint path and detect local vs Hub id.

    If ``model_id`` points to a directory containing ``config.json``, returns its absolute path
    and ``True`` (caller should pass ``local_files_only=True`` to ``from_pretrained``).

    If the string looks like a local path (absolute or ./ ../) but no ``config.json`` is found,
    raises ``FileNotFoundError`` with a clear message instead of letting HF treat it as a repo id
    (which yields ``HFValidationError`` on paths like ``/XYFS02/...``).
    """
    if not isinstance(model_id, str):
        return model_id, False  # type: ignore[return-value]
    s = model_id.strip()
    if not s:
        return model_id, False
    for candidate in (s, os.path.abspath(os.path.expanduser(s))):
        cfg = os.path.join(candidate, "config.json")
        if os.path.isfile(cfg):
            return os.path.abspath(os.path.dirname(cfg)), True
    if os.path.isabs(s) or s.startswith(("./", "../")):
        abs_s = os.path.abspath(os.path.expanduser(s))
        raise FileNotFoundError(
            "Local model checkpoint not found (expected a directory with config.json): "
            f"{s!r} -> {abs_s!r}. Multi-GPU / multi-node: this path must exist on every rank."
        )
    return s, False


class Qwen2VLGRPOTrainer(Trainer):
    """
    Trainer for the Group Relative Policy Optimization (GRPO) method. This algorithm was initially proposed in the
    paper [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300).

    Example:

    ```python
    from datasets import load_dataset
    from trl import GRPOTrainer

    dataset = load_dataset("trl-lib/tldr", split="train")

    trainer = GRPOTrainer(
        model="Qwen/Qwen2-0.5B-Instruct",
        reward_funcs="weqweasdas/RM-Gemma-2B",
        train_dataset=dataset,
    )

    trainer.train()
    ```

    Args:
        model (`Union[str, PreTrainedModel]`):
            Model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or
              a path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is
              loaded using [`~transformers.AutoModelForCausalLM.from_pretrained`] with the keywork arguments
              in `args.model_init_kwargs`.
            - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
            Reward functions to be used for computing the rewards. To compute the rewards, we call all the reward
            functions with the prompts and completions and sum the rewards. Can be either:

            - A single reward function, such as:
                - A string: The *model ID* of a pretrained model hosted inside a model repo on huggingface.co, or a
                path to a *directory* containing model weights saved using
                [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
                using [`~transformers.AutoModelForSequenceClassification.from_pretrained`] with `num_labels=1` and the
                keyword arguments in `args.model_init_kwargs`.
                - A [`~transformers.PreTrainedModel`] object: Only sequence classification models are supported.
                - A custom reward function: The function is provided with the prompts and the generated completions,
                  plus any additional columns in the dataset. It should return a list of rewards. For more details, see
                  [Using a custom reward function](#using-a-custom-reward-function).
            - A list of reward functions, where each item can independently be any of the above types. Mixing different
            types within the list (e.g., a string model ID and a custom reward function) is allowed.
        args ([`GRPOConfig`], *optional*, defaults to `None`):
            Configuration for this trainer. If `None`, a default configuration is used.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. It must include a column `"prompt"`. Any additional columns in the dataset is
            ignored. The format of the samples can be either:

            - [Standard](dataset_formats#standard): Each sample contains plain text.
            - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
              and content).
        eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`] or `dict[str, Union[Dataset, IterableDataset]]`):
            Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], *optional*, defaults to `None`):
            Processing class used to process the data. The padding side must be set to "left". If `None`, the
            processing class is loaded from the model's name with [`~transformers.AutoTokenizer.from_pretrained`].
        reward_processing_classes (`Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]`, *optional*, defaults to `None`):
            Processing classes corresponding to the reward functions specified in `reward_funcs`. Can be either:

            - A single processing class: Used when `reward_funcs` contains only one reward function.
            - A list of processing classes: Must match the order and length of the reward functions in `reward_funcs`.
            If set to `None`, or if an element of the list corresponding to a [`~transformers.PreTrainedModel`] is
            `None`, the tokenizer for the model is automatically loaded using [`~transformers.AutoTokenizer.from_pretrained`].
            For elements in `reward_funcs` that are custom reward functions (not [`~transformers.PreTrainedModel`]),
            the corresponding entries in `reward_processing_classes` are ignored.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*, defaults to `None`):
            List of callbacks to customize the training loop. Will add those to the list of default callbacks
            detailed in [here](https://huggingface.co/docs/transformers/main_classes/callback).

            If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
            method.
        optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of [`AdamW`] on your
            model and a scheduler given by [`get_linear_schedule_with_warmup`] controlled by `args`.
        peft_config ([`~peft.PeftConfig`], *optional*, defaults to `None`):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
    """

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,
        script_args = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
        max_pixels: Optional[int] = 12845056,
        min_pixels: Optional[int] = 3136,
        attn_implementation: str = "flash_attention_2",
    ):
        # Args
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")
            

        # Models
        # Trained model
        model_init_kwargs = args.model_init_kwargs or {}
        model_init_kwargs["attn_implementation"] = attn_implementation
        if isinstance(model, str):
            model_id = model
            model_id, _local_ckpt = _resolve_pretrained_id(model_id)
            model = model_id
            if _local_ckpt:
                model_init_kwargs.setdefault("local_files_only", True)
            torch_dtype = model_init_kwargs.get("torch_dtype")
            if isinstance(torch_dtype, torch.dtype) or torch_dtype == "auto" or torch_dtype is None:
                pass  # torch_dtype is already a torch.dtype or "auto" or None
            elif isinstance(torch_dtype, str):  # it's a str, but not "auto"
                torch_dtype = getattr(torch, torch_dtype)
                model_init_kwargs["torch_dtype"] = torch_dtype
            else:
                raise ValueError(
                    "Invalid `torch_dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
                    f"a `torch.dtype` (e.g., 'float32'), but got {torch_dtype}."
                )
            # Disable caching if gradient checkpointing is enabled (not supported)
            model_init_kwargs["use_cache"] = (
                False if args.gradient_checkpointing else model_init_kwargs.get("use_cache")
            )
            if "Qwen2-VL" in model_id:
                model = Qwen2VLForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
            elif "Qwen2.5-VL" in model_id:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
            elif "Aria" in model_id:
                model_init_kwargs.pop("use_cache")
                model = AriaForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
            else:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
                # model = Qwen2VLForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "This argument can only be used when the `model` argument is a string."
                )

        if peft_config is not None:
            model = get_peft_model(model, peft_config)

        _grpo_init_log("trainable policy weights loaded (from_pretrained / PEFT done)")

        #self.ref_model = None
        # Reference model
        if is_deepspeed_zero3_enabled():
            if "Qwen2-VL" in model_id:
                self.ref_model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
            elif "Qwen2.5-VL" in model_id:
                self.ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
            elif "Aria" in model_id:
                self.ref_model = AriaForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
            else:
                self.ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
                # self.ref_model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
        elif peft_config is None:
            # If PEFT configuration is not provided, create a reference model based on the initial model.
            self.ref_model = create_reference_model(model)
        else:
            # If PEFT is used, the reference model is not needed since the adapter can be disabled
            # to revert to the initial model.
            self.ref_model = None

        _grpo_init_log("reference model instantiated (second full load under ZeRO-3)")

        # Processing class
        if processing_class is None:
            if "Qwen2-VL" in model_id or "Qwen2.5-VL" in model_id or "Aria" in model_id:
                processing_class = AutoProcessor.from_pretrained(model_id)
                pad_token_id = processing_class.tokenizer.pad_token_id
                processing_class.pad_token_id = pad_token_id
                processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
                if "Qwen" in model_id or "Qwen2.5-VL" in model_id:
                    processing_class.image_processor.max_pixels = max_pixels
                    processing_class.image_processor.min_pixels = min_pixels
            else:
                processing_class = AutoTokenizer.from_pretrained(model.config._name_or_path, padding_side="left")
                pad_token_id = processing_class.pad_token_id

        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
        self.reward_funcs = reward_funcs

        # Reward processing class
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        else:
            if len(reward_processing_classes) != len(reward_funcs):
                raise ValueError("The number of reward processing classes must match the number of reward functions.")

        for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(reward_func.config._name_or_path)
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token
                # The reward model computes the reward for the latest non-padded token in the input sequence.
                # So it's important to set the pad token ID to the padding token ID of the processing class.
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        # Data collator
        def data_collator(features):  # No data collation is needed in GRPO
            return features

        # Training arguments
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length  # = |o_i| in the GRPO paper
        self.num_generations = args.num_generations  # = G in the GRPO paper
        self.temporal_shuffle = script_args.temporal_shuffle
        self.temporal_keyframe_mask = script_args.temporal_keyframe_mask
        self.use_gdpo_advantage = getattr(script_args, "use_gdpo_advantage", True)
        self.gdpo_weights_str = getattr(script_args, "gdpo_weights", None)
        self.gdpo_batch_normalize = getattr(script_args, "gdpo_batch_normalize", True)
        self.generation_config = GenerationConfig(
            max_new_tokens=self.max_completion_length,
            do_sample=True,
            top_p=0.95,  
            temperature=1, # HACK
            num_return_sequences=self.num_generations,
            pad_token_id=pad_token_id,
        )
        self.shuffled_num_generations = self.num_generations // 2
        self.shuffled_generation_config = GenerationConfig(
            max_new_tokens=self.max_completion_length,
            do_sample=True,
            top_p=0.95,  
            temperature=1, # HACK
            num_return_sequences=self.shuffled_num_generations,
            pad_token_id=pad_token_id,
        )
        
        self.dummy_generation_config = GenerationConfig(
            max_new_tokens=1,
            do_sample=True,
            top_p=0.95,  
            temperature=1, # HACK
            num_return_sequences=1,
            pad_token_id=pad_token_id,
        )
        self.len_control = script_args.len_control
        self.beta = args.beta
        self.script_args = script_args

        # The trainer estimates the number of FLOPs (floating-point operations) using the number of elements in the
        # input tensor associated with the key "input_ids". However, in GRPO, the sampled data does not include the
        # "input_ids" key. Instead, the available keys is "prompt". As a result, the trainer issues the warning:
        # "Could not estimate the number of tokens of the input, floating-point operations will not be computed." To
        # suppress this warning, we set the "estimate_tokens" key in the model's "warnings_issued" dictionary to True.
        # This acts as a flag to indicate that the warning has already been issued.
        model.warnings_issued["estimate_tokens"] = True

        # Initialize the metrics
        self._metrics = defaultdict(list)

        _grpo_init_log(
            "entering HF Trainer.__init__ (DeepSpeed ZeRO-3/offload can sit here silently for several minutes)..."
        )

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        _grpo_init_log("Trainer.__init__ finished; preparing reference model for inference")

        # Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
        self.model_accepts_loss_kwargs = False

        # Reference model is forward-only (KL); do not wrap with prepare_deepspeed — that allocates a full
        # optimizer (e.g. Adam exp_avg) and OOMs ZeRO-2 / tight setups next to the trainable model.
        if self.ref_model is not None:
            self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        _grpo_init_log("ref_model prepare_model done; preparing reward models if any")

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(reward_func, evaluation_mode=True)

        _grpo_init_log("Qwen2VLGRPOTrainer.__init__ complete — starting training loop next")

    def training_step(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Union[torch.Tensor, Any]],
        num_items_in_batch: Optional[int] = None,
    ) -> torch.Tensor:
        if not getattr(self, "_grpo_logged_first_training_step", False):
            self._grpo_logged_first_training_step = True
            _grpo_init_log(
                "training_step: first batch from dataloader (hang before this => Trainer.train inner loop / DeepSpeed barrier)"
            )
        return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)

    def _get_train_sampler(self):
        """DDP: optional same-`data_type` per step to keep temporal/mask collectives aligned across ranks."""
        sa = getattr(self, "script_args", None)
        ws = int(getattr(self.args, "world_size", 1) or 1)
        if (
            sa is not None
            and getattr(sa, "sync_modality_per_step", False)
            and self.train_dataset is not None
            and ws > 1
        ):
            try:
                n = len(self.train_dataset)
            except Exception:
                return super()._get_train_sampler()
            if n <= 0:
                return super()._get_train_sampler()
            cols = getattr(self.train_dataset, "column_names", None)
            if cols is None or "data_type" not in cols:
                return super()._get_train_sampler()
            try:
                try:
                    from sync_modality_sampler import SameModalityGroupedDistributedSampler
                except ImportError:
                    from open_r1.sync_modality_sampler import SameModalityGroupedDistributedSampler

                if self.is_world_process_zero():
                    print(
                        "[GRPO] SameModalityGroupedDistributedSampler (same data_type per step on all ranks).",
                        flush=True,
                    )
                return SameModalityGroupedDistributedSampler(
                    self.train_dataset,
                    num_replicas=ws,
                    rank=int(getattr(self.args, "process_index", 0)),
                    seed=int(getattr(self.args, "seed", 0) or 0),
                    shuffle=True,
                )
            except Exception as e:
                if self.is_world_process_zero():
                    print(f"[GRPO] SameModalityGroupedDistributedSampler disabled: {e}", flush=True)
                return super()._get_train_sampler()
        return super()._get_train_sampler()

    def train(self, *args, **kwargs):
        lr = os.environ.get("LOCAL_RANK", "unset")
        print(f"[GRPO train] entering super().train() LOCAL_RANK={lr}", flush=True)
        out = super().train(*args, **kwargs)
        print(f"[GRPO train] super().train() returned LOCAL_RANK={lr}", flush=True)
        return out

    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]


    # Get the per-token log probabilities for the completions for the model and the reference model
    def _get_per_token_logps(self, model, input_ids, **kwargs):
        # logits = model(input_ids, attention_mask=attention_mask, pixel_values=pixel_values, image_grid_thw=image_grid_thw).logits  # (B, L, V)
        # import pdb
        # pdb.set_trace()
        logits = model(input_ids, **kwargs).logits
        logits = logits[:, :-1, :]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred
        input_ids = input_ids[:, 1:]  # (B, L-1), exclude the first input ID since we don't have logits for it
        # Compute the log probabilities for the input tokens. Use a loop to reduce memory peak.
        per_token_logps = []
        for logits_row, input_ids_row in zip(logits, input_ids):
            log_probs = logits_row.log_softmax(dim=-1)
            token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)
            per_token_logps.append(token_log_prob)
        return torch.stack(per_token_logps)

    def _get_per_token_logps_ref_model(self, input_ids: torch.Tensor, **kwargs):
        """Reference forward for KL. Only wrap GatheredParameters when ref weights are actually ZeRO-3 partitioned."""
        if self.ref_model is None:
            raise RuntimeError("ref_model is None")
        if is_deepspeed_zero3_enabled() and _module_has_zero3_partitioned_params(self.ref_model):
            try:
                import deepspeed

                params = list(self.ref_model.parameters())
                with deepspeed.zero.GatheredParameters(params, modifier_rank=None):
                    return self._get_per_token_logps(self.ref_model, input_ids, **kwargs)
            except Exception as e:
                if self.accelerator.is_main_process:
                    print(f"[GRPO] ref ZeRO-3 gather forward failed ({e}); trying unwrap_model.", flush=True)
                um = self.accelerator.unwrap_model(self.ref_model)
                return self._get_per_token_logps(um, input_ids, **kwargs)
        return self._get_per_token_logps(self.ref_model, input_ids, **kwargs)

    def remove_none_from_data(self, data):
        for entry in data:
            if "content" in entry and isinstance(entry["content"], list):
                for sub_entry in entry["content"]:
                    if isinstance(sub_entry, dict):
                        keys_to_remove = [k for k, v in sub_entry.items() if v is None]
                        for k in keys_to_remove:
                            del sub_entry[k]
        return data

    @staticmethod
    def _resolve_video_r1_media_path(path: Any) -> str:
        """Resolve dataset `path` into an absolute filesystem path under ./Video-R1-data.

        The dataset historically used two conventions:
        - Absolute-ish repo-relative paths: `/LLaVA-.../x.mp4` (old code used `path[1:]` to drop the leading `/`)
        - Relative paths: `./LLaVA-.../x.mp4` or `LLaVA-.../x.mp4`

        This helper accepts both without requiring users to rewrite large JSON files.
        """
        if path is None:
            raise ValueError("Missing `path` for multimodal sample.")
        if not isinstance(path, str):
            raise TypeError(f"Expected `path` to be str, got {type(path)}: {path!r}")

        p = path.strip()
        # Drop leading `./` if present
        if p.startswith("./"):
            p = p[2:]
        # If it still starts with `/`, treat it as "relative to Video-R1-data root" (legacy behavior)
        if p.startswith("/"):
            p = p.lstrip("/")

        base = os.path.join(os.getcwd(), "Video-R1-data")
        base_abs = os.path.abspath(base)
        resolved = os.path.abspath(os.path.join(base_abs, p))
        # Guard against path traversal: resolved must remain under Video-R1-data root.
        if os.path.commonpath([base_abs, resolved]) != base_abs:
            raise ValueError(f"Resolved path escapes Video-R1-data root: {path!r} -> {resolved!r}")
        return resolved


    # Trainer "prepares" the inputs before calling `compute_loss`. It converts to tensor and move to device.
    # Since we preprocess the data in `compute_loss`, we need to override this method to skip this step.
    def _prepare_inputs(self, inputs: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
        return inputs

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")

        call_i = getattr(self, "_grpo_loss_call_seq", 0)
        _grpo_trace_first_loss(call_i, "compute_loss: start")

        if not getattr(self, "_grpo_logged_first_compute_loss", False):
            self._grpo_logged_first_compute_loss = True
            ex0 = inputs[0] if inputs else {}
            _grpo_init_log(
                "compute_loss: first batch entered "
                f"(data_type={ex0.get('data_type')!r}, path={ex0.get('path')!r}); "
                "if log stops here, check Video-R1-data symlink + decord/video file on NFS."
            )
    
        # This trainer's multimodal path is implemented for per-device batch_size=1.
        # It reads vision inputs/masks from inputs[0] only; batch>1 would silently mismatch text/video.
        if len(inputs) != 1 and inputs and inputs[0].get("data_type") in ("image", "video"):
            raise ValueError(
                f"Multimodal GRPO currently requires batch_size=1, got len(inputs)={len(inputs)}."
            )
        
        

        prompts = [x["prompt"] for x in inputs]
        prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]

                
        
        input_copy = copy.deepcopy(inputs[0]['prompt'])
        
        input_copy = self.remove_none_from_data(input_copy)
        
        dt0 = inputs[0].get("data_type")
        if dt0 in ("image", "video"):
            resolved_media = self._resolve_video_r1_media_path(inputs[0].get("path"))
            if not _place_resolved_media_path(input_copy, dt0, resolved_media):
                raise RuntimeError(
                    f"No {{type:{dt0}}} content placeholder found in prompt to attach media path "
                    f"(problem_id={inputs[0].get('problem_id')})."
                )
            
        try:
            image_inputs, video_inputs, video_kwargs = process_vision_info(input_copy, return_video_kwargs=True)
        except Exception as e:
            # Robustness: do NOT silently fall back to hard-coded local paths.
            # If process_vision_info fails, we either use an optional on-machine fallback (only if the file exists),
            # or raise a clear error to avoid training on incorrect modalities.
            if self.accelerator.is_main_process:
                print(f"process_vision_info failed: {type(e).__name__}: {e}")

            fallback_ok = False
            if inputs[0].get('data_type') == 'image':
                fallback_path = os.getcwd() + "/Video-R1-data" + "/Math/Multimath-300k/17ff4c7d14c388134de02381b1fc2824.png"
                if os.path.isfile(fallback_path):
                    input_copy[0]["content"][0]["image"] = fallback_path
                    fallback_ok = True
            elif inputs[0].get('data_type') == 'video':
                fallback_path = os.getcwd() + "/Video-R1-data" + "/LLaVA-Video-178K/liwei_youtube_videos/videos/youtube_video_2024/ytb_7nRmsEw7nsE.mp4"
                if os.path.isfile(fallback_path):
                    input_copy[0]["content"][0]["video"] = fallback_path
                    fallback_ok = True

            if not fallback_ok:
                raise RuntimeError(
                    f"process_vision_info failed and fallback not available "
                    f"(data_type={inputs[0].get('data_type')}, path={inputs[0].get('path')})."
                ) from e

            image_inputs, video_inputs, video_kwargs = process_vision_info(input_copy, return_video_kwargs=True)

        # DEBUG (print once): verify keyframe mask exists and is non-zero.
        # This does not affect training results; it only helps confirm whether the masked branch can trigger.
        if (
            self.temporal_keyframe_mask
            and self.accelerator.is_main_process
            and not hasattr(self, "_mask_dbg_pre_once")
        ):
            self._mask_dbg_pre_once = True
            try:
                km = _keyframe_mask_from_prompt(input_copy)
                import qwen_vl_utils as _qv_dbg

                print(
                    "[MASK_PRE]",
                    "has_keyframe_mask:", km is not None,
                    "len:", (len(km) if km is not None else None),
                    "any_nonzero:", (any(bool(x) for x in km) if km is not None else None),
                    "type:", type(km),
                    "qwen_vl_utils:", getattr(_qv_dbg, "__file__", "?"),
                )
            except Exception as e:
                print("[MASK_PRE] inspect failed:", e)

        # Avoid double-rescale warnings: if upstream produced float tensors in [0,1],
        # convert back to 0..255 so the processor's rescale path stays consistent.
        def _to_0_255_if_unit(x):
            if isinstance(x, torch.Tensor) and x.dtype.is_floating_point:
                try:
                    mx = float(x.max().item()) if x.numel() > 0 else 0.0
                    if mx <= 1.5:
                        return (x * 255.0).clamp(0, 255)
                except Exception:
                    return x
            return x

        if isinstance(video_inputs, list) and len(video_inputs) > 0:
            video_inputs = [_to_0_255_if_unit(v) for v in video_inputs]
        if isinstance(image_inputs, list) and len(image_inputs) > 0:
            image_inputs = [_to_0_255_if_unit(im) for im in image_inputs]
        
        
        prompt_inputs = self.processing_class(
            text=copy.deepcopy(prompts_text),
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )
        
        
        prompt_inputs = super()._prepare_inputs(prompt_inputs)

        # Robustness: generation can crash when Qwen2.5-VL receives inconsistent modality metadata.
        # Keep only the visual keys consistent with data_type and ensure *_nums agrees with *_grid_thw.
        data_type = inputs[0].get("data_type", None)
        VIDEO_KEYS = ("pixel_values_videos", "video_grid_thw", "second_per_grid_ts", "video_nums")
        IMAGE_KEYS = ("pixel_values", "image_grid_thw", "image_nums")

        def _sum_counts(x) -> Optional[int]:
            """Best-effort sum of modality counts across different container types.

            Important: some transformers processors may return scalar/iterable-like objects that are not list/tuple
            or Tensor, but still behave like an iterable of counts (e.g. array scalar wrappers). We handle those too.
            """
            try:
                if x is None:
                    return None
                if isinstance(x, torch.Tensor):
                    if x.numel() == 0:
                        return None
                    return int(x.sum().item())
                if isinstance(x, (list, tuple)):
                    if len(x) == 0:
                        return None
                    return int(sum(int(v) for v in x))
                if isinstance(x, (int, float)):
                    return int(x)
                if hasattr(x, "item"):
                    return int(x.item())
                if hasattr(x, "size") and hasattr(x, "sum"):
                    # numpy / other array-like
                    if int(x.size) == 0:
                        return None
                    return int(x.sum())
                # Last-resort: iterable of counts (e.g. numpy scalar wrappers that define __iter__)
                try:
                    seq = list(x)  # may raise TypeError
                    if len(seq) == 0:
                        return None
                    return int(sum(int(v) for v in seq))
                except Exception:
                    return None
            except Exception:
                return None
            return None

        def _drop_keys(d: dict, keys: tuple[str, ...]) -> None:
            for k in keys:
                d.pop(k, None)

        def _ensure_visual_kwargs_consistent(d: dict, dt: Optional[str]) -> None:
            if dt == "image":
                _drop_keys(d, VIDEO_KEYS)
            elif dt == "video":
                _drop_keys(d, IMAGE_KEYS)

            v_sum = _sum_counts(d.get("video_nums"))
            i_sum = _sum_counts(d.get("image_nums"))

            # If counts say "0", we must not keep the corresponding modality keys.
            if v_sum == 0 and any(k in d for k in VIDEO_KEYS):
                _drop_keys(d, VIDEO_KEYS)
            if i_sum == 0 and any(k in d for k in IMAGE_KEYS):
                _drop_keys(d, IMAGE_KEYS)

            # Strong guard: if grid exists but counts are missing/unknown/non-positive, drop to avoid generate() crashes.
            # This should only affect malformed / decode-failed samples; well-formed samples always have valid counts.
            if d.get("video_grid_thw", None) is not None and (v_sum is None or v_sum <= 0):
                _drop_keys(d, VIDEO_KEYS)
            if d.get("image_grid_thw", None) is not None and (i_sum is None or i_sum <= 0):
                _drop_keys(d, IMAGE_KEYS)

            # If grid exists but size mismatches, drop the modality keys to avoid generate() crashing.
            vgt = d.get("video_grid_thw", None)
            if vgt is not None and v_sum is not None:
                try:
                    if hasattr(vgt, "shape") and int(vgt.shape[0]) != int(v_sum):
                        _drop_keys(d, VIDEO_KEYS)
                except Exception:
                    pass
            igt = d.get("image_grid_thw", None)
            if igt is not None and i_sum is not None:
                try:
                    if hasattr(igt, "shape") and int(igt.shape[0]) != int(i_sum):
                        _drop_keys(d, IMAGE_KEYS)
                except Exception:
                    pass

        _ensure_visual_kwargs_consistent(prompt_inputs, data_type)


        # fix prompt_inputs["input_ids"] length issue
        if self.max_prompt_length is not None:
            prompt_inputs["input_ids"] = prompt_inputs["input_ids"][:, -self.max_prompt_length :]
            prompt_inputs["attention_mask"] = prompt_inputs["attention_mask"][:, -self.max_prompt_length :]

        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

        
        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]
            
        base_prompts = prompts
        if self.temporal_shuffle and video_inputs:
            indices = torch.randperm(video_inputs[0].size(0))
            shuffled_video_inputs = [video_inputs[0][indices]]
            shuffled_prompt_inputs = self.processing_class(
                text=copy.deepcopy(prompts_text),
                images=image_inputs,
                videos=shuffled_video_inputs,
                return_tensors="pt",
                padding=True,
                padding_side="left",
                add_special_tokens=False,
            )
            shuffled_prompt_inputs = super()._prepare_inputs(shuffled_prompt_inputs)
            _ensure_visual_kwargs_consistent(shuffled_prompt_inputs, data_type)
            shuffled_prompt_ids, shuffled_prompt_mask = shuffled_prompt_inputs["input_ids"], shuffled_prompt_inputs["attention_mask"]
            if self.max_prompt_length is not None:
                shuffled_prompt_ids = shuffled_prompt_ids[:, -self.max_prompt_length :]
                shuffled_prompt_mask = shuffled_prompt_mask[:, -self.max_prompt_length :]
        
        
        # Generate completions
        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
            prompt_completion_ids = unwrapped_model.generate(**prompt_inputs, generation_config=self.generation_config)
            prompt_length = prompt_ids.size(1)
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            completion_ids = prompt_completion_ids[:, prompt_length:]
            prompt_mask = prompt_mask.repeat_interleave(self.num_generations, dim=0)
            
            if self.temporal_shuffle:
                
                if video_inputs:
            
                    shuffled_prompt_completion_ids = unwrapped_model.generate(**shuffled_prompt_inputs, generation_config=self.shuffled_generation_config)
                    shuffled_prompt_length = shuffled_prompt_ids.size(1)
                    shuffled_prompt_ids = shuffled_prompt_completion_ids[:, :shuffled_prompt_length]
                    shuffled_completion_ids = shuffled_prompt_completion_ids[:, shuffled_prompt_length:]
                    shuffled_prompt_mask = prompt_mask.repeat_interleave(self.shuffled_num_generations, dim=0)
                    
                else:
                    
                    shuffled_prompt_completion_ids = unwrapped_model.generate(**prompt_inputs, generation_config=self.dummy_generation_config)

        
        if self.accelerator.is_main_process and os.getenv("GRPO_LOG_PROBLEM_ID", "").lower() in (
            "1",
            "true",
            "yes",
        ):
            print("problem_id:", inputs[0].get("problem_id"))
        if not getattr(self, "_grpo_logged_post_generate_once", False):
            self._grpo_logged_post_generate_once = True
            _grpo_init_log(
                "after generate: policy forward for per-token logps next — step 0 is often very slow "
                "(ZeRO-3 comms + vision + num_generations sequences); then ref KL forward."
            )

        # Mask everything after the first EOS token
        is_eos = completion_ids == self.processing_class.eos_token_id
        device = self.accelerator.device
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        # Concatenate prompt_mask with completion_mask for logit computation
        # attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B*G, P+C)
        # pixel_values = prompt_inputs["pixel_values"].repeat(self.num_generations, 1)
        # image_grid_thw = prompt_inputs["image_grid_thw"].repeat_interleave(self.num_generations, dim=0)
        

        
        prompt_inputs.pop("input_ids")
        prompt_inputs.pop("attention_mask")
        
        if inputs[0]['data_type'] == 'image':
            # Only repeat keys that still exist after our modality hard-guards.
            if "pixel_values" in prompt_inputs:
                prompt_inputs["pixel_values"] = prompt_inputs["pixel_values"].repeat(len(prompt_completion_ids), 1)
            if "image_grid_thw" in prompt_inputs:
                prompt_inputs["image_grid_thw"] = prompt_inputs["image_grid_thw"].repeat(len(prompt_completion_ids), 1)
        # import pdb; pdb.set_trace()
        

        if inputs[0]['data_type'] == 'video':
            # Only repeat keys that still exist after our modality hard-guards.
            if "pixel_values_videos" in prompt_inputs:
                prompt_inputs["pixel_values_videos"] = prompt_inputs["pixel_values_videos"].repeat(len(prompt_completion_ids), 1)
            if "video_grid_thw" in prompt_inputs:
                prompt_inputs["video_grid_thw"] = prompt_inputs["video_grid_thw"].repeat(len(prompt_completion_ids), 1)
            if 'second_per_grid_ts' in prompt_inputs: # this two lines could be deleted: https://github.com/tulerfeng/Video-R1/issues/73
                del prompt_inputs["second_per_grid_ts"]
                # prompt_inputs["second_per_grid_ts"] = torch.tensor(prompt_inputs["second_per_grid_ts"]).repeat(len(prompt_completion_ids), 1)
        
        
        
        
        _grpo_trace_first_loss(call_i, "before policy _get_per_token_logps (ZeRO-3 fwd)")
        try:
            per_token_logps = self._get_per_token_logps(model, prompt_completion_ids, **prompt_inputs)
            per_token_logps = per_token_logps[:, prompt_length - 1 :]
        except Exception as e:
            # Do NOT silently fall back to text-only forward: that would compute logps under different
            # conditioning than generation (multimodal), corrupting the loss in a hard-to-debug way.
            raise RuntimeError(f"Error computing per_token_logps under multimodal kwargs: {e}") from e
        _grpo_trace_first_loss(call_i, "after policy _get_per_token_logps")

        # no_grad: DeepSpeed ZeRO must not run under inference_mode. Clone ids/kwargs: `generate()` can leave
        # inference-tagged tensors; in-place DS comm then raises "Inplace update to inference tensor...".
        with torch.no_grad():
            try:
                _grpo_trace_first_loss(call_i, "before ref / KL per_token_logps")
                ref_ids = prompt_completion_ids.clone()
                ref_kw = _clone_tensor_kwargs(prompt_inputs)
                if self.ref_model is not None:
                    ref_per_token_logps = self._get_per_token_logps_ref_model(ref_ids, **ref_kw)
                else:
                    with _peft_disable_adapters_context(self.accelerator.unwrap_model(model)):
                        ref_per_token_logps = self._get_per_token_logps(model, ref_ids, **ref_kw)
                ref_per_token_logps = ref_per_token_logps[:, prompt_length - 1 :]
                _grpo_trace_first_loss(call_i, "after ref / KL per_token_logps")
            except Exception as e:
                print(
                    f"Error computing ref_per_token_logps: {e}. Retrying with reduced inputs or zeros.",
                    flush=True,
                )
                try:
                    ref_ids2 = prompt_completion_ids.clone()
                    if self.ref_model is not None:
                        ref_per_token_logps = self._get_per_token_logps_ref_model(ref_ids2)
                    else:
                        with _peft_disable_adapters_context(self.accelerator.unwrap_model(model)):
                            ref_per_token_logps = self._get_per_token_logps(model, ref_ids2)
                    ref_per_token_logps = ref_per_token_logps[:, prompt_length - 1 :]
                except Exception:
                    ref_per_token_logps = torch.zeros_like(per_token_logps)

        # Compute the KL divergence between the model and the reference model
        
        x_clamped = torch.clamp(ref_per_token_logps - per_token_logps, min=-10, max=10)  # 限制 x 的范围
        per_token_kl = torch.exp(x_clamped) - x_clamped - 1
        _grpo_trace_first_loss(call_i, "before decode/rewards/temporal (CPU-heavy possible)")

        if self.temporal_shuffle and video_inputs:
            shuffled_completions = self.processing_class.batch_decode(shuffled_completion_ids, skip_special_tokens=True)
            if is_conversational(inputs[0]):
                shuffled_completions = [[{"role": "assistant", "content": shuffled_completion}] for shuffled_completion in shuffled_completions]
                
            # Compute the rewards
            shuffled_prompts = [prompt for prompt in base_prompts for _ in range(self.shuffled_num_generations)]
            shuffled_rewards_per_func = torch.zeros(len(shuffled_prompts), len(self.reward_funcs), device=device)
            for i, (reward_func, reward_processing_class) in enumerate(
                zip(self.reward_funcs, self.reward_processing_classes)
            ):
                # Repeat all input columns (but "prompt" and "completion") to match the number of generations
                shuffled_reward_kwargs = {key: [] for key in inputs[0].keys() if key not in ["prompt", "completion"]}
                for key in shuffled_reward_kwargs:
                    for example in inputs:
                        # Repeat each value in the column for `num_generations` times
                        shuffled_reward_kwargs[key].extend([example[key]] * self.shuffled_num_generations)
                shuffled_output_reward_func = reward_func(prompts=shuffled_prompts, completions=shuffled_completions, **shuffled_reward_kwargs)
                shuffled_rewards_per_func[:, i] = torch.tensor(shuffled_output_reward_func, dtype=torch.float32, device=device)

            _grpo_trace_first_loss(call_i, "after shuffled-video reward block")

        # Decode the generated completions
        completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        if is_conversational(inputs[0]):
            completions = [[{"role": "assistant", "content": completion}] for completion in completions]
            
        # Compute the rewards
        prompts = [prompt for prompt in base_prompts for _ in range(self.num_generations)]
        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            # Repeat all input columns (but "prompt" and "completion") to match the number of generations
            reward_kwargs = {key: [] for key in inputs[0].keys() if key not in ["prompt", "completion"]}
            for key in reward_kwargs:
                for example in inputs:
                    # Repeat each value in the column for `num_generations` times
                    reward_kwargs[key].extend([example[key]] * self.num_generations)
            output_reward_func = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
            rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        _grpo_trace_first_loss(call_i, "after main decode+rewards")

        # mask_rewards：诊断标量（1.0=通过阈值，0.0=未通过，0.5=未进入视频时序块）。
        # shuffle_signal / mask_signal：与 completion 行对齐的稀疏 bonus（0 或 0.3），写入 GDPO 矩阵。
        # 各 rank 须预分配同形状张量并统一 gather，否则混合 image/video batch 会 NCCL 死锁。
        mask_rewards = torch.tensor([0.5], device=device)
        _n_rf = rewards_per_func.size(0)
        shuffle_signal = torch.zeros(_n_rf, device=device, dtype=torch.float32)
        mask_signal = torch.zeros(_n_rf, device=device, dtype=torch.float32)

        if video_inputs and (self.temporal_shuffle or self.temporal_keyframe_mask):
            _grpo_trace_first_loss(call_i, "enter video temporal/mask branch")
            temporal_rewards_per_func = rewards_per_func.clone()

            acc_mean = temporal_rewards_per_func[:, 0].mean()

            if self.temporal_shuffle:
                shuffled_acc_mean = shuffled_rewards_per_func[:, 0].mean()
                # shuffle bonus：原序 accuracy 不低于打乱序的 80% → 模型依赖正确时序 → shuffle_signal=0.3
                if acc_mean >= 0.8 * shuffled_acc_mean:
                    row_ok = temporal_rewards_per_func[:, 0] > 0.1
                    shuffle_signal[row_ok] = 0.3
                    temporal_rewards = torch.tensor([1.0], device=device)
                else:
                    temporal_rewards = torch.tensor([0.0], device=device)
            else:
                temporal_rewards = torch.tensor([0.0], device=device)

            # --- 掩码支路（temporal_keyframe_mask）---
            # 对 mask==1（高运动时间步）整帧 (C,H,W) 置零后再 generate，得 masked_acc_mean。
            # 与主路 acc_mean 对比：若 masked_acc_mean >= 0.8*acc_mean，说明去掉运动峰仍能答对，
            # 则对 accuracy>0.1 的行写入 mask_signal=0.3（鼓励不过度依赖运动峰值帧）。
            masked_acc_mean = None
            if self.temporal_keyframe_mask:
                if os.environ.get("GRPO_SKIP_MASKED_VIDEO_GENERATE", "").lower() in ("1", "true", "yes"):
                    _grpo_trace_first_loss(
                        call_i,
                        "masked branch skipped (GRPO_SKIP_MASKED_VIDEO_GENERATE=1 — avoids 2nd generate hang)",
                    )
                else:
                    try:
                        _grpo_trace_first_loss(call_i, "masked branch: keyframe lookup")
                        keyframe_mask = _keyframe_mask_from_prompt(input_copy)

                        if keyframe_mask is not None and video_inputs:
                            mask_tensor = torch.tensor(keyframe_mask, dtype=torch.bool, device=video_inputs[0].device)
                            # 掩码全 0 或与 T 不一致时跳过，避免与主路等价的冗余 generate
                            if mask_tensor.numel() == video_inputs[0].shape[0] and mask_tensor.any():
                                if self.accelerator.is_main_process and not hasattr(self, "_mask_dbg_once"):
                                    self._mask_dbg_once = True
                                    try:
                                        print(
                                            f"[MASK] triggered: mask_sum={int(mask_tensor.sum().item())}/{int(mask_tensor.numel())}"
                                        )
                                    except Exception:
                                        print("[MASK] triggered")
                                masked_video = video_inputs[0].clone()
                                masked_video[mask_tensor] = 0  # mask==1 的时间步整帧置零（消融高运动帧）
                                masked_video_inputs = [masked_video]

                                masked_prompt_inputs = self.processing_class(
                                    text=copy.deepcopy(prompts_text),
                                    images=image_inputs,
                                    videos=masked_video_inputs,
                                    return_tensors="pt",
                                    padding=True,
                                    padding_side="left",
                                    add_special_tokens=False,
                                )
                                masked_prompt_inputs = super()._prepare_inputs(masked_prompt_inputs)
                                _ensure_visual_kwargs_consistent(masked_prompt_inputs, data_type)
                                masked_prompt_ids = masked_prompt_inputs["input_ids"]
                                if self.max_prompt_length is not None:
                                    masked_prompt_ids = masked_prompt_ids[:, -self.max_prompt_length :]
                                    masked_prompt_inputs["input_ids"] = masked_prompt_inputs["input_ids"][
                                        :, -self.max_prompt_length :
                                    ]
                                    masked_prompt_inputs["attention_mask"] = masked_prompt_inputs["attention_mask"][
                                        :, -self.max_prompt_length :
                                    ]

                                masked_prompt_length = masked_prompt_ids.size(1)
                                masked_num_generations = max(1, self.num_generations // 2)
                                masked_generation_config = copy.deepcopy(self.generation_config)
                                masked_generation_config.num_return_sequences = masked_num_generations

                                _grpo_trace_first_loss(call_i, "masked branch: before 2nd generate")
                                with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
                                    masked_prompt_completion_ids = unwrapped_model.generate(
                                        **masked_prompt_inputs, generation_config=masked_generation_config
                                    )
                                _grpo_trace_first_loss(call_i, "masked branch: after 2nd generate")
                                masked_completion_ids = masked_prompt_completion_ids[:, masked_prompt_length:]
                                masked_completions = self.processing_class.batch_decode(
                                    masked_completion_ids, skip_special_tokens=True
                                )
                                if is_conversational(inputs[0]):
                                    masked_completions = [
                                        [{"role": "assistant", "content": c}] for c in masked_completions
                                    ]

                                acc_idx = 0
                                for i_rf, rf in enumerate(self.reward_funcs):
                                    if callable(rf) and getattr(rf, "__name__", "") == "accuracy_reward":
                                        acc_idx = i_rf
                                        break

                                masked_prompts = [
                                    prompt for prompt in base_prompts for _ in range(masked_num_generations)
                                ]
                                masked_reward_kwargs = {
                                    key: []
                                    for key in inputs[0].keys()
                                    if key not in ["prompt", "completion"]
                                }
                                for key in masked_reward_kwargs:
                                    for example in inputs:
                                        masked_reward_kwargs[key].extend(
                                            [example[key]] * masked_num_generations
                                        )

                                masked_output_reward = self.reward_funcs[acc_idx](
                                    prompts=masked_prompts,
                                    completions=masked_completions,
                                    **masked_reward_kwargs,
                                )
                                masked_acc = torch.tensor(masked_output_reward, dtype=torch.float32, device=device)
                                per_example_masked_acc = masked_acc.view(-1, masked_num_generations).mean(dim=1)
                                for ex, v in zip(inputs, per_example_masked_acc.tolist()):
                                    ex["masked_reward"] = float(v)
                                masked_acc_mean = per_example_masked_acc.mean()
                    except Exception as e:
                        print(f"masked reward computation failed: {e}")
                        masked_acc_mean = None

            # 汇总 mask_rewards 诊断值与 mask_signal bonus 列（不再改写 accuracy 列本身）
            if self.temporal_keyframe_mask:
                if masked_acc_mean is not None:
                    ma = masked_acc_mean.item() if isinstance(masked_acc_mean, torch.Tensor) else float(masked_acc_mean)
                    am = acc_mean.item() if isinstance(acc_mean, torch.Tensor) else float(acc_mean)
                    if self.accelerator.is_main_process and os.getenv("GRPO_LOG_MASK_DEBUG", "").lower() in (
                        "1",
                        "true",
                        "yes",
                    ):
                        if not hasattr(self, "_mask_dbg_acc_once"):
                            self._mask_dbg_acc_once = True
                            print(f"[MASK] masked_acc_mean={ma:.4f} acc_mean={am:.4f}")
                    if ma >= 0.8 * am:
                        # 掩码路仍接近主路 → 不过度依赖高运动帧 → 写入 mask_signal
                        mask_rewards = torch.tensor([1.0], device=device)
                        row_ok = temporal_rewards_per_func[:, 0] > 0.1
                        mask_signal[row_ok] = 0.3
                    else:
                        mask_rewards = torch.tensor([0.0], device=device)
                else:
                    mask_rewards = torch.tensor([0.0], device=device)
            else:
                mask_rewards = torch.tensor([0.5], device=device)

            rewards_aug = torch.cat(
                [temporal_rewards_per_func, shuffle_signal.unsqueeze(1), mask_signal.unsqueeze(1)],
                dim=1,
            )
            rewards = rewards_aug.sum(dim=1)
            _grpo_trace_first_loss(call_i, "after video temporal/mask branch")
        else:
            temporal_rewards = torch.tensor([0.5], device=device)
            rewards = rewards_per_func.sum(dim=1)

        n_comp = rewards_per_func.size(0)
        length_col = torch.zeros(n_comp, device=device, dtype=torch.float32)

        if self.len_control:
            mem_rewards = [0] * self.num_generations
            mask = rewards_per_func[:, 0] > 0.1
            lenth_list = completion_mask.sum(1)
            selected_indices = torch.nonzero(mask, as_tuple=True)[0].tolist()
                    
            if len(selected_indices) > 1:     
                for idx in selected_indices:
                    if 320 <= lenth_list[idx] <= 512:
                        length_col[idx] = 0.2
                        rewards[idx] += 0.2
        
        # keep stdout quieter on multi-GPU runs

        # Advantages: GDPO-style (per-column group z-score + weighted sum) or classic GRPO scalar norm
        if self.use_gdpo_advantage:
            if video_inputs and (self.temporal_shuffle or self.temporal_keyframe_mask):
                gdpo_mat = torch.cat(
                    [
                        temporal_rewards_per_func,
                        shuffle_signal.unsqueeze(1),
                        mask_signal.unsqueeze(1),
                    ],
                    dim=1,
                )
                if self.len_control:
                    gdpo_mat = torch.cat([gdpo_mat, length_col.unsqueeze(1)], dim=1)
            else:
                gdpo_mat = rewards_per_func
                if self.len_control:
                    gdpo_mat = torch.cat([gdpo_mat, length_col.unsqueeze(1)], dim=1)
            gw = _parse_gdpo_weights(self.gdpo_weights_str, gdpo_mat.size(1), device, gdpo_mat.dtype)
            advantages = _gdpo_weighted_advantage(gdpo_mat, self.num_generations, gw)
            if self.gdpo_batch_normalize:
                advantages = _gdpo_batch_normalize_advantages(advantages, self.accelerator)
        else:
            mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
            std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
            mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
            std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
            advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)
        
        # if self.len_control and len(selected_indices) == self.num_generations:
        #     for idx in range(len(rewards)):
        #         advantages[idx] += (mem_rewards[idx] - 0.2) * 2

        # x - x.detach() allows for preserving gradients from x
        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)
        per_token_loss = -(per_token_loss - self.beta * per_token_kl)
        # per_token_loss = -per_token_loss
        loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
       
            
        # import pdb
        # pdb.set_trace()

        _grpo_trace_first_loss(call_i, "before dist.all_gather metrics tail")
        # Log the metrics: torch.distributed.all_gather (Accelerate gather_for_metrics hangs here under DS ZeRO)
        completion_length = _gather_metrics_1d_fp32(self.accelerator, completion_mask.sum(dim=1)).mean().item()
        self._metrics["completion_length"].append(completion_length)

        reward_per_func = _gather_metrics_2d_fp32(self.accelerator, rewards_per_func).mean(0)
        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            self._metrics[f"rewards/{reward_func_name}"].append(reward_per_func[i].item())
        
        gathered_rewards = _gather_metrics_1d_fp32(self.accelerator, rewards)
        
        num_devices = gathered_rewards.size(0) // self.num_generations 
        rewards_per_device = gathered_rewards.view(num_devices, self.num_generations)
        wrong_devices = (rewards_per_device <= 1).all(dim=1)
        wrong_ratio = wrong_devices.sum().item() / num_devices
        
        correct_devices = (rewards_per_device >= 2).all(dim=1)
        correct_ratio = correct_devices.sum().item() / num_devices
        
        self._metrics["all_wrong"].append(wrong_ratio)
        self._metrics["all_correct"].append(correct_ratio)
        
        if self.temporal_shuffle or self.temporal_keyframe_mask:
            shuffle_signal_mean = _gather_metrics_1d_fp32(self.accelerator, shuffle_signal).mean().item()
            mask_signal_mean = _gather_metrics_1d_fp32(self.accelerator, mask_signal).mean().item()
            temporal_rewards_list = _gather_metrics_1d_fp32(self.accelerator, temporal_rewards.reshape(-1))
            self._metrics["temporal_rewards"].append(temporal_rewards_list.mean().item())
            mask_rewards_list = _gather_metrics_1d_fp32(self.accelerator, mask_rewards.reshape(-1))
            self._metrics["mask_rewards"].append(mask_rewards_list.mean().item())
            self._metrics["rewards/shuffle_signal"].append(shuffle_signal_mean)
            self._metrics["rewards/mask_signal"].append(mask_signal_mean)
        
        self._metrics["reward"].append(_gather_metrics_1d_fp32(self.accelerator, rewards).mean().item())

        std_for_log = rewards.view(-1, self.num_generations).std(dim=1, unbiased=False).repeat_interleave(
            self.num_generations, dim=0
        )
        self._metrics["reward_std"].append(_gather_metrics_1d_fp32(self.accelerator, std_for_log).mean().item())

        mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
        self._metrics["kl"].append(_gather_metrics_1d_fp32(self.accelerator, mean_kl.reshape(-1)).mean().item())

        _grpo_trace_first_loss(call_i, "compute_loss: returning loss (Trainer backward/step next)")
        self._grpo_loss_call_seq = call_i + 1

        return loss

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}  # average the metrics
        logs = {**logs, **metrics}
        if self.is_world_process_zero():
            gs = int(getattr(self.state, "global_step", 0))
            ls = max(1, int(getattr(self.args, "logging_steps", 500)))
            if gs > 0 and gs % ls == 0:
                parts = [f"[GRPO round] global_step={gs}"]
                for k in sorted(logs.keys()):
                    v = logs[k]
                    if isinstance(v, float):
                        parts.append(f"{k}={v:.6f}")
                    else:
                        parts.append(f"{k}={v}")
                print(" | ".join(parts), flush=True)
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:  # transformers<=4.46
            super().log(logs)
        self._metrics.clear()

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]

        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        citation = textwrap.dedent(
            """\
            @article{zhihong2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            """
        )

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.get_url() if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            paper_id="2402.03300",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))
