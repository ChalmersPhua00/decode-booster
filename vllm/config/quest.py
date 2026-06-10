# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import hashlib
from typing import Any

from pydantic import Field
from pydantic.dataclasses import dataclass

from vllm.config.utils import config


@config
@dataclass
class QuestConfig:
    """Configuration for Quest sparse KV cache selection during decode.

    Quest reduces decode-time attention work by selecting only the most
    relevant KV cache blocks per sequence, scored via an upper-bound
    inner-product estimate that uses per-block K min/max bounding boxes
    as compact metadata. Selection is adaptive top-p (score_threshold): each
    KV head keeps its highest-scoring blocks until their cumulative normalized
    score reaches the threshold, and the per-head picks are unioned into one
    shared block table. There is no fixed per-sequence block budget.

    Reference: Tang et al., "Quest: Query-Aware Sparsity for Efficient
    Long-Context LLM Inference" (ICML 2024).
    https://arxiv.org/abs/2406.10774
    """

    score_threshold: float = 0.9
    """Top-p threshold tau in (0, 1). Per (sequence, KV head), block scores are
    normalized into shares (clamp negatives to 0, divide by the per-head sum),
    then blocks are kept highest-share-first until the cumulative mass reaches
    tau. Higher tau keeps more blocks (closer to dense); lower tau is sparser.
    The number of selected blocks adapts per head and per step -- there is no
    fixed budget."""

    skip_layers: list[int] = Field(default_factory=lambda: [0, 1])
    """Layer indices that run with dense attention (no sparsification).
    Defaults to [0, 1] matching Quest's 'skip first two layers' heuristic
    -- early layers tend to have less concentrated attention patterns."""

    min_seq_length: int = 2048 # 128 * 16
    """Sequences shorter than this many tokens use dense attention.
    Sparsification only helps when the sequence is long."""

    selector_update_interval: int = 1
    """How often (in decode steps) to rerun the block-selection scoring.
    1 = recompute every step (default, safest).
    N > 1 = reuse the previous selection for N-1 steps and recompute on
    every N-th step. Consecutive decode tokens attend to nearly the same
    blocks, so N=4 typically has negligible quality impact while cutting
    scoring overhead by ~4x and lowering the crossover context length.
    Has no effect on graph structure — excluded from compute_hash."""

    def compute_hash(self) -> str:
        """Hash factors that affect the computation graph.

        skip_layers changes which layers route through the sparse path.
        score_threshold and min_seq_length are runtime values that do not
        change graph shapes (the union table width is always M).
        """
        factors: list[Any] = [
            tuple(sorted(self.skip_layers)),
        ]
        hash_str = hashlib.md5(
            str(factors).encode(), usedforsecurity=False
        ).hexdigest()[:10]
        return hash_str