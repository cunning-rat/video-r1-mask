# SPDX-License-Identifier: Apache-2.0
"""分布式采样器：每步各 rank 使用相同 data_type（image / video / other）。

背景：GRPO 视频 batch 会走 shuffle / 掩码支路并触发 gather_for_metrics；若同一步内
某 rank 处理 image、另一 rank 处理 video，集合通信路径不一致会导致 NCCL 死锁。
本采样器将同模态样本分组并按 world_size 截断，保证每 optimizer step 模态一致。
"""

from __future__ import annotations

import random
from typing import Iterator, List

from torch.utils.data import Sampler


class SameModalityGroupedDistributedSampler(Sampler[int]):
    """按 data_type 分组后再分发给各 rank 的 DistributedSampler 替代实现。"""

    def __init__(
        self,
        dataset,
        num_replicas: int,
        rank: int,
        *,
        seed: int = 0,
        shuffle: bool = True,
    ) -> None:
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0
        if self.num_replicas <= 0:
            raise ValueError("num_replicas must be positive")
        self._order: List[int] = []
        self._build_order()

    def _build_order(self) -> None:
        r = self.num_replicas
        n = len(self.dataset)
        if n == 0:
            self._order = []
            return

        cols = getattr(self.dataset, "column_names", None)
        if cols is None or "data_type" not in cols:
            order = list(range(n))
            m = (len(order) // r) * r
            self._order = order[:m]
            return

        dt_col = self.dataset["data_type"]
        image_idx: List[int] = [i for i, d in enumerate(dt_col) if d == "image"]
        video_idx: List[int] = [i for i, d in enumerate(dt_col) if d == "video"]
        other_idx: List[int] = [i for i, d in enumerate(dt_col) if d not in ("image", "video")]

        rng = random.Random(self.seed + self.epoch)

        def trunc(lst: List[int]) -> List[int]:
            q = (len(lst) // r) * r
            return lst[:q]

        if self.shuffle:
            rng.shuffle(image_idx)
            rng.shuffle(video_idx)
            rng.shuffle(other_idx)

        order: List[int] = []
        for lst in (video_idx, image_idx, other_idx):
            order.extend(trunc(lst))
        self._order = order

    def __iter__(self) -> Iterator[int]:
        r = self.num_replicas
        if r <= 0 or len(self._order) == 0:
            return
        rank = self.rank
        for t in range(len(self._order) // r):
            yield self._order[t * r + rank]

    def __len__(self) -> int:
        r = self.num_replicas
        if r <= 0:
            return 0
        return len(self._order) // r

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._build_order()
