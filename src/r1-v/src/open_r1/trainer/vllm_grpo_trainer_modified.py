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
from contextlib import nullcontext
from collections import defaultdict
from typing import Any, Callable, Optional, Union
from accelerate.utils.other import is_compiled_module
from accelerate.utils import broadcast_object_list, gather, gather_object
import torch
import torch.utils.data
import transformers
import warnings
from unittest.mock import patch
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

from trl.data_utils import (
    apply_chat_template,
    is_conversational,
    maybe_apply_chat_template,
)
from trl.import_utils import is_vllm_available

from trl.models import create_reference_model, unwrap_model_for_generation
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import generate_model_card, get_comet_experiment_url, pad
from trl import GRPOTrainer

from trainer.grpo_trainer import _resolve_pretrained_id

import copy

if is_peft_available():
    from peft import PeftConfig, get_peft_model

if is_vllm_available():
    from vllm import LLM, SamplingParams

if is_wandb_available():
    import wandb
import torch.nn as nn
from torch.utils.data import Sampler
import gc
from qwen_vl_utils import process_vision_info

# What we call a reward function is a callable that takes a list of prompts and completions and returns a list of
# rewards. When it's a string, it's a model ID, so it's loaded as a pretrained model.
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


def _module_has_zero3_partitioned_params(module: nn.Module) -> bool:
    return any(getattr(p, "ds_tensor", None) is not None for p in module.parameters())


def _dist_all_gather_cat(x: torch.Tensor) -> torch.Tensor:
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


def _peft_disable_adapters_context(model: nn.Module):
    if hasattr(model, "disable_adapters"):
        return model.disable_adapters()
    if hasattr(model, "disable_adapter"):
        return model.disable_adapter()
    return nullcontext()


def _iter_prompt_content_dicts(conversation: list):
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
    for ele in _iter_prompt_content_dicts(conversation):
        if data_type == "video" and ele.get("type") == "video":
            ele["video"] = resolved_path
            return True
        if data_type == "image" and ele.get("type") == "image":
            ele["image"] = resolved_path
            return True
    return False


def _keyframe_mask_from_prompt(conversation: list):
    """从 prompt content dict 读取 `_keyframe_mask`（与 grpo_trainer 中实现一致）。"""
    for ele in _iter_prompt_content_dicts(conversation):
        if "_keyframe_mask" in ele:
            return ele.get("_keyframe_mask")
    return None


def _clone_tensor_kwargs(kwargs: dict) -> dict:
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
    """GDPO step-3: batch-wise normalize combined advantages (global batch, all ranks)."""
    flat = pre_bn.reshape(-1).to(dtype=torch.float32)
    gathered = _gather_metrics_1d_fp32(accelerator, flat)
    m = gathered.mean()
    s = gathered.std(unbiased=False).clamp_min(eps)
    return ((pre_bn.to(dtype=torch.float32) - m) / s).to(dtype=pre_bn.dtype)


class Qwen2VLGRPOVLLMTrainerModified(Trainer):
    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,
        script_args = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[
            Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]
        ] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[
            Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]
        ] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[
            Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]
        ] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
        # qwen2-vl related params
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
            if (
                isinstance(torch_dtype, torch.dtype)
                or torch_dtype == "auto"
                or torch_dtype is None
            ):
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
                False
                if args.gradient_checkpointing
                else model_init_kwargs.get("use_cache")
            )
            if "Qwen2-VL" in model_id:
                model = Qwen2VLForConditionalGeneration.from_pretrained(
                    model, **model_init_kwargs
                )
            elif "Qwen2.5-VL" in model_id:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model, **model_init_kwargs
                )
            elif "Aria" in model_id:
                model_init_kwargs.pop("use_cache")
                model = AriaForConditionalGeneration.from_pretrained(
                    model, **model_init_kwargs
                )
            else:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model, **model_init_kwargs)
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "This argument can only be used when the `model` argument is a string."
                )

        if peft_config is not None:
            model = get_peft_model(model, peft_config)

        # Reference model
        if is_deepspeed_zero3_enabled():
            if "Qwen2-VL" in model_id:
                self.ref_model = Qwen2VLForConditionalGeneration.from_pretrained(
                    model_id, **model_init_kwargs
                )
            elif "Qwen2.5-VL" in model_id:
                self.ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id, **model_init_kwargs
                )
            elif "Aria" in model_id:
                self.ref_model = AriaForConditionalGeneration.from_pretrained(
                    model_id, **model_init_kwargs
                )
            else:
                self.ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id, **model_init_kwargs
                )
        elif peft_config is None:
            # If PEFT configuration is not provided, create a reference model based on the initial model.
            self.ref_model = create_reference_model(model)
        else:
            # If PEFT is used, the reference model is not needed since the adapter can be disabled
            # to revert to the initial model.
            self.ref_model = None

        # Processing class
        if processing_class is None:
            if "Qwen" in model_id or "Aria" in model_id:
                processing_class = AutoProcessor.from_pretrained(model_id)
                pad_token_id = processing_class.tokenizer.pad_token_id
                processing_class.pad_token_id = pad_token_id
                processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
                if "Qwen" in model_id:
                    processing_class.image_processor.max_pixels = max_pixels
                    processing_class.image_processor.min_pixels = min_pixels
            else:
                processing_class = AutoTokenizer.from_pretrained(
                    model.config._name_or_path, padding_side="left"
                )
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
                raise ValueError(
                    "The number of reward processing classes must match the number of reward functions."
                )

        for i, (reward_processing_class, reward_func) in enumerate(
            zip(reward_processing_classes, reward_funcs)
        ):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(
                        reward_func.config._name_or_path
                    )
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = (
                        reward_processing_class.eos_token
                    )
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
        self.max_completion_length = (
            args.max_completion_length
        )  # = |o_i| in the GRPO paper
        self.num_generations = args.num_generations  # = G in the GRPO paper
        self.temporal_shuffle = script_args.temporal_shuffle
        self.temporal_keyframe_mask = script_args.temporal_keyframe_mask
        self.use_gdpo_advantage = getattr(script_args, "use_gdpo_advantage", True)
        self.gdpo_weights_str = getattr(script_args, "gdpo_weights", None)
        self.gdpo_batch_normalize = getattr(script_args, "gdpo_batch_normalize", True)
        self.generation_config = GenerationConfig(
            max_new_tokens=self.max_completion_length,
            do_sample=True,
            temperature=1,  # HACK
            num_return_sequences=self.num_generations,
            pad_token_id=pad_token_id,
        )
        self.beta = args.beta
        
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
        self.use_vllm = args.use_vllm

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
        # Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
        self.model_accepts_loss_kwargs = False

        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError(
                    "vLLM is not available and `use_vllm` is set to True. Please install vLLM with "
                    "`pip install vllm` to use it."
                )

            if self.accelerator.is_main_process:
                vllm_device = self.args.vllm_device
                if vllm_device == "auto":
                    vllm_device = f"cuda:{self.accelerator.num_processes}"  # take the next GPU idx
                # Check that the requested device is available
                if (
                    vllm_device.split(":")[0] == "cuda"
                    and int(vllm_device.split(":")[1]) >= torch.cuda.device_count()
                ):
                    raise ValueError(
                        f"The requested device for vllm ({vllm_device}) is not available. You are likely using vLLM "
                        "without restricting the number of GPUs for training. Set the `--num_processes` argument to a "
                        "value lower than the number of GPUs available on your machine—typically, reducing it by one "
                        f"is sufficient. In your case: `--num_processes {torch.cuda.device_count() - 1}`."
                    )
                # Check that the requested device is not also used for training
                if vllm_device in {
                    f"cuda:{idx}" for idx in range(self.accelerator.num_processes)
                }:
                    warnings.warn(
                        f"The requested device {vllm_device} is also used for training. This may lead to unexpected "
                        "behavior. It is recommended to use a dedicated device for vLLM."
                    )
                # vLLM is not compatible with accelerate. So we need to patch it to make sure we can (1) place the vLLM
                # model on the desired device (world_size_patch) and (2) avoid a test that is not designed for our
                # setting (profiling_patch).
                world_size_patch = patch(
                    "torch.distributed.get_world_size", return_value=1
                )
                profiling_patch = patch(
                    "vllm.worker.worker.Worker._assert_memory_footprint_increased_during_profiling",
                    return_value=None,
                )
                with world_size_patch, profiling_patch:
                    print("vllm is running on: ", vllm_device)
                    self.llm = LLM(
                        model=model.name_or_path,
                        device=vllm_device,
                        gpu_memory_utilization=self.args.vllm_gpu_memory_utilization,
                        dtype=torch.bfloat16,
                        # Automatic Prefix Caching caches the KV cache of existing queries, so that a new query can
                        # directly reuse the KV cache if it shares the same prefix with one of the existing queries.
                        # This is particularly useful here because we generate completions from the same prompts.
                        enable_prefix_caching=True,
                        enforce_eager=True,
                        mm_processor_kwargs=(
                            {
                                "max_pixels": max_pixels,
                                "min_pixels": min_pixels,
                            }
                            # if "Qwen2-VL" in model_id or "Qwen2.5-VL" in model_id
                            if False
                            else None
                        ),
                        max_model_len=args.max_prompt_length + args.max_completion_length,
                    )
                self.sampling_params = SamplingParams(
                    temperature=1.0,
                    top_p=0.95,
                    max_tokens=self.max_completion_length,
                )

            self._last_loaded_step = 0  # tag to avoid useless loading during grad accumulation

            # When using vLLM, the main process is responsible for loading the model weights. This can cause process
            # desynchronization and seems to lead to DeepSpeed hanging during initialization. To prevent this, we
            # synchronize all processes after vLLM has been fully initialized.
            self.accelerator.wait_for_everyone()
        else:
            raise ValueError(
                "GRPOVLLMTrainerModified only supports vllm generation, please set --use_vllm True"
            )

        if self.ref_model is not None:
            self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(reward_func, evaluation_mode=True)

    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    def _get_train_sampler(self):
        """DDP: optional same-`data_type` per step (see grpo_trainer.Qwen2VLGRPOTrainer)."""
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
        """Reference forward for KL (GatheredParameters only if ref weights are ZeRO-3 partitioned)."""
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

    # Trainer "prepares" the inputs before calling `compute_loss`. It converts to tensor and move to device.
    # Since we preprocess the data in `compute_loss`, we need to override this method to skip this step.
    def _prepare_inputs(
        self, inputs: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        return inputs
    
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

        Supports both legacy `/...` paths (old code used `path[1:]`) and common `./...` relative paths.
        """
        if path is None:
            raise ValueError("Missing `path` for multimodal sample.")
        if not isinstance(path, str):
            raise TypeError(f"Expected `path` to be str, got {type(path)}: {path!r}")

        p = path.strip()
        if p.startswith("./"):
            p = p[2:]
        if p.startswith("/"):
            p = p.lstrip("/")

        base = os.path.join(os.getcwd(), "Video-R1-data")
        base_abs = os.path.abspath(base)
        resolved = os.path.abspath(os.path.join(base_abs, p))
        if os.path.commonpath([base_abs, resolved]) != base_abs:
            raise ValueError(f"Resolved path escapes Video-R1-data root: {path!r} -> {resolved!r}")
        return resolved



    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")

        # This trainer's multimodal path is implemented for per-device batch_size=1.
        # It reads vision inputs/masks from inputs[0] only; batch>1 would silently mismatch text/video.
        if len(inputs) != 1 and inputs and inputs[0].get("data_type") in ("image", "video"):
            raise ValueError(
                f"Multimodal GRPO currently requires batch_size=1, got len(inputs)={len(inputs)}."
            )
        # Compute the per-token log probabilities for the model
        
        
        device = self.accelerator.device
        prompts = [x["prompt"] for x in inputs]
        # images = [x["image"] for x in inputs]
        prompts_text = [
            maybe_apply_chat_template(example, self.processing_class)["prompt"]
            for example in inputs
        ]
        
        input_copy = copy.deepcopy(inputs[0]['prompt'])
        
        input_copy = self.remove_none_from_data(input_copy)
        
        data_type = inputs[0]['data_type']
        
        if data_type in ("image", "video"):
            resolved_media = self._resolve_video_r1_media_path(inputs[0].get("path"))
            if not _place_resolved_media_path(input_copy, data_type, resolved_media):
                raise RuntimeError(
                    f"No {{type:{data_type}}} content placeholder found in prompt to attach media path "
                    f"(problem_id={inputs[0].get('problem_id')})."
                )
        
        
        image_inputs, video_inputs, video_kwargs = process_vision_info(input_copy, return_video_kwargs=True)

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
        
        mm_data = [[data_type, image_inputs if image_inputs else video_inputs]]
        prompt_inputs = super()._prepare_inputs(prompt_inputs)

        # Robustness: keep modality kwargs consistent (avoid video_nums==0 with video_grid_thw present).
        VIDEO_KEYS = ("pixel_values_videos", "video_grid_thw", "second_per_grid_ts", "video_nums")
        IMAGE_KEYS = ("pixel_values", "image_grid_thw", "image_nums")

        def _sum_counts(x):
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
                    if int(x.size) == 0:
                        return None
                    return int(x.sum())
                # Last-resort: iterable of counts
                try:
                    seq = list(x)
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

        def _ensure_visual_kwargs_consistent(d: dict, dt: str) -> None:
            if dt == "image":
                _drop_keys(d, VIDEO_KEYS)
            elif dt == "video":
                _drop_keys(d, IMAGE_KEYS)

            v_sum = _sum_counts(d.get("video_nums"))
            i_sum = _sum_counts(d.get("image_nums"))

            if v_sum == 0 and any(k in d for k in VIDEO_KEYS):
                _drop_keys(d, VIDEO_KEYS)
            if i_sum == 0 and any(k in d for k in IMAGE_KEYS):
                _drop_keys(d, IMAGE_KEYS)

            # Strong guard: if grid exists but counts are missing/unknown/non-positive, drop to avoid downstream crashes.
            if d.get("video_grid_thw", None) is not None and (v_sum is None or v_sum <= 0):
                _drop_keys(d, VIDEO_KEYS)
            if d.get("image_grid_thw", None) is not None and (i_sum is None or i_sum <= 0):
                _drop_keys(d, IMAGE_KEYS)

            # If grid exists but size mismatches, drop the modality keys to avoid downstream crashes.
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
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
        
        if self.max_prompt_length is not None:
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]
            
            
        if self.temporal_shuffle:
            if video_inputs:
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
                # Keep the multimodal payload aligned with the shuffled inputs.
                shuffled_mm_payload = image_inputs if image_inputs else shuffled_video_inputs
                shuffled_mm_data = [[self.accelerator.process_index, data_type, shuffled_mm_payload]]
                shuffled_prompt_inputs = super()._prepare_inputs(shuffled_prompt_inputs)
                _ensure_visual_kwargs_consistent(shuffled_prompt_inputs, data_type)
                shuffled_prompt_ids, shuffled_prompt_mask = shuffled_prompt_inputs["input_ids"], shuffled_prompt_inputs["attention_mask"]
                if self.max_prompt_length is not None:
                    shuffled_prompt_ids = shuffled_prompt_ids[:, -self.max_prompt_length :]
                    shuffled_prompt_mask = shuffled_prompt_mask[:, -self.max_prompt_length :]
            else:
                shuffled_mm_data = [None]
                    
            

        if self.args.use_vllm:
            # First, have main process load weights if needed
            if self.state.global_step != self._last_loaded_step:
                with unwrap_model_for_generation(
                    self.model,
                    self.accelerator,
                    gather_deepspeed3_params=True,  # TODO: fix this, self.args.ds3_gather_for_generation,
                ) as unwrapped_model:
                    if is_compiled_module(unwrapped_model):
                        state_dict = unwrapped_model._orig_mod.state_dict()
                    else:
                        state_dict = unwrapped_model.state_dict()
                if self.accelerator.is_main_process:
                    llm_model = (
                        self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                    )
                    # import pdb
                    # pdb.set_trace()
                    llm_model.load_weights(state_dict.items())
                self._last_loaded_step = self.state.global_step

            # Generate completions using vLLM: gather all prompts and use them in a single call in the main process
            all_prompts_text = gather_object(prompts_text)
            all_mm_data = gather_object(mm_data)
            # group into pairs
            all_multimodal_inputs = []

            if self.temporal_shuffle: 
                shuffled_all_mm_data_none = gather_object(shuffled_mm_data)
                shuffled_all_mm_data = [x for x in shuffled_all_mm_data_none if x]
                shuffled_all_multimodal_inputs = []

            # 2. Refer to TobiasLee's implementation suggestions
            # this is a better implementation for vLLM sampling.
            for prompt, mm_item in zip(all_prompts_text, all_mm_data):
                all_multimodal_inputs.append({"prompt": prompt, "multi_modal_data": {mm_item[0]: mm_item[1]}})
            
            if self.temporal_shuffle and shuffled_all_mm_data!=[]: 
                for mm_item in shuffled_all_mm_data:    
                    shuffled_all_multimodal_inputs.append({"prompt": all_prompts_text[mm_item[0]], "multi_modal_data": {mm_item[1]: mm_item[2]}})
            
            # Create sampling params with num_generations
            if self.accelerator.is_main_process:
                # Clone to avoid modifying original params
                sampling_params = copy.deepcopy(self.sampling_params)
                sampling_params.n = self.num_generations
                # Single generate call with all prompts
                if self.accelerator.is_main_process:
                    outputs = self.llm.generate(
                        all_multimodal_inputs,
                        sampling_params=sampling_params,
                        use_tqdm=False,
                    )
                # Flatten outputs: [prompt1_gen1, prompt1_gen2, ..., prompt2_gen1, prompt2_gen2, ...]
                completion_ids = [out.token_ids for completion in outputs for out in completion.outputs]                
                
                if self.temporal_shuffle and shuffled_all_mm_data!=[]:
                    # Clone to avoid modifying original params
                    shuffled_sampling_params = copy.deepcopy(self.sampling_params)
                    shuffled_sampling_params.n = self.num_generations // 2
                    # Single generate call with all prompts
                    if self.accelerator.is_main_process:
                        shuffled_outputs = self.llm.generate(
                            shuffled_all_multimodal_inputs,
                            sampling_params=shuffled_sampling_params,
                            use_tqdm=False,
                        )
                    # Flatten outputs: [prompt1_gen1, prompt1_gen2, ..., prompt2_gen1, prompt2_gen2, ...]
                    shuffled_completion_ids = [out.token_ids for completion in shuffled_outputs for out in completion.outputs]
                    expected = len(shuffled_all_multimodal_inputs) * (self.num_generations // 2)
                    if len(shuffled_completion_ids) != expected:
                        raise RuntimeError(
                            "vLLM shuffled generation length mismatch: "
                            f"len(shuffled_completion_ids)={len(shuffled_completion_ids)} vs expected={expected} "
                            f"(inputs={len(shuffled_all_multimodal_inputs)}, n={self.num_generations // 2})."
                        )
                
                
            else:
                completion_ids = [None] * len(all_multimodal_inputs) * self.num_generations
                
                if self.temporal_shuffle and shuffled_all_mm_data!=[]:
                    shuffled_completion_ids = [None] * len(shuffled_all_multimodal_inputs) * (self.num_generations // 2)
                    
            
            # broadcast and slice
            completion_ids = broadcast_object_list(completion_ids, from_process=0)
            process_slice = slice(
                self.accelerator.process_index * len(prompts) * self.num_generations,
                (self.accelerator.process_index + 1) * len(prompts) * self.num_generations,
            )
            completion_ids = completion_ids[process_slice]

            # Pad the completions, and concatenate them with the prompts
            completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids]
            completion_ids = pad(
                completion_ids, padding_value=self.processing_class.pad_token_id
            )
            prompt_ids = prompt_ids.repeat_interleave(self.num_generations, dim=0)
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)

            prompt_length = prompt_ids.size(1)
            
            # Debug prints can spam logs on multi-GPU; keep it quiet.
            if self.accelerator.is_main_process:
                print('prompt_length:', prompt_length)
            
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            completion_ids = prompt_completion_ids[:, prompt_length:]
            prompt_mask = prompt_mask.repeat_interleave(self.num_generations, dim=0)
            
            
            if self.temporal_shuffle and shuffled_all_mm_data!=[]:
                # broadcast and slice
                shuffled_completion_ids = broadcast_object_list(shuffled_completion_ids, from_process=0)
                expected = len(shuffled_all_multimodal_inputs) * (self.num_generations // 2)
                if len(shuffled_completion_ids) != expected:
                    raise RuntimeError(
                        "shuffled completion broadcast length mismatch: "
                        f"len(shuffled_completion_ids)={len(shuffled_completion_ids)} vs expected={expected}."
                    )
                process_id_list = []
                for mm_item in shuffled_all_mm_data:
                    process_id_list += [mm_item[0]] * len(prompts) * (self.num_generations // 2)

                if len(process_id_list) != len(shuffled_completion_ids):
                    raise RuntimeError(
                        "shuffled completion alignment mismatch: "
                        f"len(process_id_list)={len(process_id_list)} vs len(shuffled_completion_ids)={len(shuffled_completion_ids)}. "
                        "This would silently mis-assign shuffled generations to processes."
                    )
                    
                if video_inputs:
                    cur_shuffled_completion_ids = []
                    for i in range(len(process_id_list)):
                        if self.accelerator.process_index == process_id_list[i]:
                            cur_shuffled_completion_ids.append(shuffled_completion_ids[i])

                    # Pad the completions, and concatenate them with the prompts
                    cur_shuffled_completion_ids = [torch.tensor(ids, device=device) for ids in cur_shuffled_completion_ids]
                    cur_shuffled_completion_ids = pad(
                        cur_shuffled_completion_ids, padding_value=self.processing_class.pad_token_id
                    )
                    shuffled_completion_ids = cur_shuffled_completion_ids

            
        else:
            raise ValueError("Only vLLM generation is supported in this version ")

        # below are the same with yifan's code
        # Mask everything after the first EOS token
        is_eos = completion_ids == self.processing_class.eos_token_id
        device = self.accelerator.device
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()


        
        prompt_inputs.pop("input_ids")
        prompt_inputs.pop("attention_mask")
        
        if data_type == 'image':
            # Only repeat keys that still exist after our modality hard-guards.
            if "pixel_values" in prompt_inputs:
                prompt_inputs["pixel_values"] = prompt_inputs["pixel_values"].repeat(len(prompt_completion_ids), 1)
            if "image_grid_thw" in prompt_inputs:
                prompt_inputs["image_grid_thw"] = prompt_inputs["image_grid_thw"].repeat(len(prompt_completion_ids), 1)
        # import pdb; pdb.set_trace()
        

        if data_type == 'video':
            # Only repeat keys that still exist after our modality hard-guards.
            if "pixel_values_videos" in prompt_inputs:
                prompt_inputs["pixel_values_videos"] = prompt_inputs["pixel_values_videos"].repeat(len(prompt_completion_ids), 1)
            if "video_grid_thw" in prompt_inputs:
                prompt_inputs["video_grid_thw"] = prompt_inputs["video_grid_thw"].repeat(len(prompt_completion_ids), 1)
            if 'second_per_grid_ts' in prompt_inputs:
                del prompt_inputs["second_per_grid_ts"]
                
        # import pdb
        # pdb.set_trace()
                
        # per_token_logps = self._get_per_token_logps(model, prompt_completion_ids, attention_mask, pixel_values, image_grid_thw)
        per_token_logps = self._get_per_token_logps(model, prompt_completion_ids, **prompt_inputs)
        # Get rid of the prompt (-1 because of the shift done in get_per_token_logps)
        per_token_logps = per_token_logps[:, prompt_length - 1 :]
        
        gc.collect()
        torch.cuda.empty_cache()
                
        with torch.no_grad():
            ref_ids = prompt_completion_ids.clone()
            ref_kw = _clone_tensor_kwargs(prompt_inputs)
            if self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps_ref_model(ref_ids, **ref_kw)
            else:
                with _peft_disable_adapters_context(self.accelerator.unwrap_model(model)):
                    ref_per_token_logps = self._get_per_token_logps(model, ref_ids, **ref_kw)
        ref_per_token_logps = ref_per_token_logps[:, prompt_length - 1 :]
        
        x_clamped = torch.clamp(ref_per_token_logps - per_token_logps, min=-10, max=10)  # 限制 x 的范围
        per_token_kl = torch.exp(x_clamped) - x_clamped - 1

        gc.collect()
        torch.cuda.empty_cache()

        base_prompts = prompts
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
                
                

        # Decode the generated completions
        completions = self.processing_class.batch_decode(
            completion_ids, skip_special_tokens=True
        )
        if is_conversational(inputs[0]):
            completions = [
                [{"role": "assistant", "content": completion}]
                for completion in completions
            ]

        # Compute the rewards
        prompts = [prompt for prompt in base_prompts for _ in range(self.num_generations)]
        rewards_per_func = torch.zeros(
            len(prompts), len(self.reward_funcs), device=device
        )
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            reward_kwargs = {
                key: []
                for key in inputs[0].keys()
                if key not in ["prompt", "completion"]
            }
            for key in reward_kwargs:
                for example in inputs:
                    # Repeat each value in the column for `num_generations` times
                    reward_kwargs[key].extend([example[key]] * self.num_generations)
            output_reward_func = reward_func(
                prompts=prompts, completions=completions, **reward_kwargs
            )
            rewards_per_func[:, i] = torch.tensor(
                output_reward_func, dtype=torch.float32, device=device
            )

        # 与 grpo_trainer 一致：temporal_keyframe_mask 时对 mask==1 帧整帧置零后再 generate
        masked_acc_mean = None
        if self.temporal_keyframe_mask and video_inputs:
            if os.environ.get("GRPO_SKIP_MASKED_VIDEO_GENERATE", "").lower() in ("1", "true", "yes"):
                pass
            else:
                try:
                    keyframe_mask = _keyframe_mask_from_prompt(input_copy)

                    if keyframe_mask is not None:
                        mask_tensor = torch.tensor(keyframe_mask, dtype=torch.bool, device=video_inputs[0].device)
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
                            masked_video[mask_tensor] = 0  # mask==1：消融高运动时间步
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

                            with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
                                masked_prompt_completion_ids = unwrapped_model.generate(
                                    **masked_prompt_inputs, generation_config=masked_generation_config
                                )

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
                                    masked_reward_kwargs[key].extend([example[key]] * masked_num_generations)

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

        # rewards_per_func = gather(rewards_per_func)
        # # Sum the rewards from all reward functions
        # rewards = rewards_per_func.sum(dim=1)
        
        # process_slice = slice(
        #     self.accelerator.process_index * len(prompts),
        #     (self.accelerator.process_index + 1) * len(prompts),
        # )
        
        # rewards = rewards[process_slice]

        mask_rewards = torch.tensor([0.5], device=device)
        _n_rf = rewards_per_func.size(0)
        shuffle_signal = torch.zeros(_n_rf, device=device, dtype=torch.float32)
        mask_signal = torch.zeros(_n_rf, device=device, dtype=torch.float32)

        if video_inputs and (self.temporal_shuffle or self.temporal_keyframe_mask):
            temporal_rewards_per_func = rewards_per_func.clone()

            acc_mean = temporal_rewards_per_func[:, 0].mean()

            if self.temporal_shuffle:
                shuffled_acc_mean = shuffled_rewards_per_func[:, 0].mean()
                if acc_mean >= 0.8 * shuffled_acc_mean:
                    row_ok = temporal_rewards_per_func[:, 0] > 0.1
                    shuffle_signal[row_ok] = 0.3
                    temporal_rewards = torch.tensor([1.0], device=device)
                else:
                    temporal_rewards = torch.tensor([0.0], device=device)
            else:
                temporal_rewards = torch.tensor([0.0], device=device)

            if self.temporal_keyframe_mask:
                if masked_acc_mean is not None:
                    ma = masked_acc_mean.item() if isinstance(masked_acc_mean, torch.Tensor) else float(masked_acc_mean)
                    am = acc_mean.item() if isinstance(acc_mean, torch.Tensor) else float(acc_mean)
                    if self.accelerator.is_main_process and not hasattr(self, "_mask_dbg_acc_once"):
                        self._mask_dbg_acc_once = True
                        print(f"[MASK] masked_acc_mean={ma:.4f} acc_mean={am:.4f}")
                    if ma >= 0.8 * am:
                        # 掩码路仍接近主路 → mask_signal=0.3（逻辑同 grpo_trainer）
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
        else:
            temporal_rewards = torch.tensor([0.5], device=device)
            rewards = rewards_per_func.sum(dim=1)

        n_comp = rewards_per_func.size(0)
        length_col = torch.zeros(n_comp, device=device, dtype=torch.float32)

        if self.len_control:
            mask = rewards_per_func[:, 0] > 0.1
            lenth_list = completion_mask.sum(1)
            selected_indices = torch.nonzero(mask, as_tuple=True)[0].tolist()
            if len(selected_indices) > 1:
                for idx in selected_indices:
                    if 320 <= lenth_list[idx] <= 512:
                        length_col[idx] = 0.2
                        rewards[idx] += 0.2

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

        # x - x.detach() allows for preserving gradients from x
        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)
        per_token_loss = -(per_token_loss - self.beta * per_token_kl)
        # per_token_loss = -per_token_loss
        loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
       
            
        # import pdb
        # pdb.set_trace()

        # Log the metrics (fp32/detach — safer NCCL gather under DeepSpeed)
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
        

        return loss
    


        
    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}  # average the metrics

        # This method can be called both in training and evaluation. When called in evaluation, the keys in `logs`
        # start with "eval_". We need to add the prefix "eval_" to the keys in `metrics` to match the format.
        if next(iter(logs.keys())).startswith("eval_"):
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:  # transformers<=4.46
            super().log(logs)
        self._metrics.clear()
