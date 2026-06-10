# SPDX-License-Identifier: Apache-2.0
"""Quest sparse KV selection (union, top-p) for the FlashAttention backend.

Each KV block is scored by Quest's min/max bounding-box upper bound
(score = q_pos . K_max + q_neg . K_min) using compact per-block K min/max
metadata. Selection is adaptive TOP-P (no fixed budget):

  1. Per KV head, sum the (clamped-positive) block scores.
  2. Normalize each block's score by that per-head sum -> shares.
  3. Keep blocks highest-share-first until the cumulative mass reaches
     `score_threshold` (nucleus selection).

The per-head keep sets are UNIONed into one shared (num_seqs, M) block table
that every head attends over, so a block one head wants intensely is available
to every head. The number of selected blocks adapts per head and per step to
the score distribution and `score_threshold` -- there is no fixed page budget.

Decode-only (forward() gates on max_seqlen_q == 1). No cascade-attention
support (falls through to dense).

Tracing
-------
Set QUEST_TRACE=1 to emit one CSV line per decode step to QUEST_TRACE_FILE
(default /tmp/quest_trace.csv). Columns:
  layer_idx, step, num_seqs,
  blocks_before (max across seqs), blocks_after (mean union size),
  tokens_before (max), tokens_after, compression_ratio.
"""

import csv
import os
import threading
import torch

# ---------------------------------------------------------------------------
# Trace state — initialised lazily on first call when QUEST_TRACE=1
# ---------------------------------------------------------------------------
_trace_enabled: bool = os.environ.get("QUEST_TRACE", "0") == "1"
_trace_file: str = os.environ.get("QUEST_TRACE_FILE", "/tmp/quest_trace.csv")
_trace_lock = threading.Lock()
_trace_writer: "csv.writer | None" = None
_trace_fh = None
_trace_step: dict[int, int] = {}  # layer_idx -> call count

_TRACE_COLS = [
    "layer_idx", "step", "num_seqs",
    "blocks_before", "blocks_after",
    "tokens_before", "tokens_after",
    "compression_ratio",
]


def _get_writer():
    global _trace_writer, _trace_fh
    if _trace_writer is None:
        _trace_fh = open(_trace_file, "w", newline="", buffering=1)
        _trace_writer = csv.writer(_trace_fh)
        _trace_writer.writerow(_TRACE_COLS)
    return _trace_writer


def _record(layer_idx: int, num_seqs: int,
            blocks_before: int, blocks_after: int,
            tokens_before: int, tokens_after: int) -> None:
    with _trace_lock:
        step = _trace_step.get(layer_idx, 0)
        _trace_step[layer_idx] = step + 1
        ratio = blocks_after / blocks_before if blocks_before > 0 else 1.0
        _get_writer().writerow([
            layer_idx, step, num_seqs,
            blocks_before, blocks_after,
            tokens_before, tokens_after,
            f"{ratio:.4f}",
        ])


def quest_select_blocks_union(
    query: torch.Tensor,
    metadata: torch.Tensor,
    block_table: torch.Tensor,
    seqused_k: torch.Tensor,
    score_threshold: float,
    block_size: int,
    num_query_heads: int,
    num_kv_heads: int,
    layer_idx: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Union-of-per-head-top-p selection into ONE shared block table.

    Args:
        query: (num_tokens, num_query_heads, head_size) - post-RoPE. For pure
            decode num_tokens == num_seqs.
        metadata: (num_blocks+1, 2, num_kv_heads, head_size). Slot 0 = K min,
            slot 1 = K max per block. Row num_blocks is the overflow row.
        block_table: (num_seqs, M). Padded with arbitrary values past each
            seq's real block count.
        seqused_k: (num_seqs,). Valid KV tokens per seq.
        score_threshold: tau in (0, 1). Per head, keep blocks highest-share
            first until their cumulative normalized score reaches tau.
        layer_idx: for tracing only.

    Returns:
        union_block_table: (num_seqs, M) int32.
        new_seqused_k: (num_seqs,) = union_counts * block_size (GPU tensor).
        new_max_seqlen_k: int = M * block_size (CPU-side, no sync).
    """
    num_seqs = block_table.size(0)
    M = block_table.size(1)  # tensor shape — CPU-side, no sync
    blocks_per_seq = (seqused_k + block_size - 1) // block_size

    # No page_budget: the union table spans the full pre-allocated width M.
    # Per-seq seqused_k still reflects each sequence's real union size, so FA
    # only processes the selected blocks per sequence. M is static (set at vLLM
    # startup), so torch.compile does not retrace as the sequence length grows.
    U = M

    # === Per-KV-head sign-split GQA aggregation (no cancellation) ===
    heads_per_group = num_query_heads // num_kv_heads
    q_grouped = query.contiguous().view(num_seqs, num_kv_heads, heads_per_group, -1)
    q_pos = q_grouped.clamp_min(0).sum(dim=2)   # (S, Hkv, hs)
    q_neg = q_grouped.clamp_max(0).sum(dim=2)

    # === Gather per-block K min/max metadata ===
    col_idx = torch.arange(M, device=block_table.device)
    valid_mask = col_idx[None, :] < blocks_per_seq[:, None]   # (S, M)
    safe_block_table = torch.where(
        valid_mask, block_table, torch.zeros_like(block_table)
    )
    gathered = metadata[safe_block_table]        # (S, M, 2, Hkv, hs)
    meta_min = gathered[:, :, 0]
    meta_max = gathered[:, :, 1]

    # === Per-KV-head bounding-box upper-bound scores: (S, M, Hkv) ===
    upper = q_pos[:, None] * meta_max + q_neg[:, None] * meta_min
    score_per_head = upper.sum(dim=-1)           # (S, M, Hkv)

    last_pos = (blocks_per_seq - 1).clamp_min(0)
    has_blocks = blocks_per_seq > 0
    last_idx = torch.where(has_blocks, last_pos, torch.zeros_like(last_pos))

    # === Top-p selection per head ===
    # Normalize each block's score by the per-head sum of scores, then keep
    # blocks highest-share-first until the cumulative mass reaches the
    # threshold (nucleus selection). clamp_min(0): the upper bound can be
    # negative for anti-aligned blocks; those get a zero share, are never
    # selected, and keep the denominator a well-defined positive sum. fp32 for
    # a stable cumulative sum over thousands of blocks.
    valid3 = valid_mask[:, :, None]
    pos = score_per_head.float().clamp_min(0.0).masked_fill(~valid3, 0.0)
    shares = pos / pos.sum(dim=1, keepdim=True).clamp_min(1e-8)  # (S, M, Hkv)
    sorted_shares, sorted_idx = shares.sort(dim=1, descending=True)
    cum_before = torch.cumsum(sorted_shares, dim=1) - sorted_shares  # exclusive
    keep_sorted = cum_before < score_threshold   # includes the crossing block
    keep = torch.zeros_like(shares, dtype=torch.bool)
    keep.scatter_(1, sorted_idx, keep_sorted)
    keep &= valid3

    # === Union across heads + force each seq's last (filling) block ===
    presence = keep.any(dim=2)                   # (S, M)
    presence.scatter_(1, last_idx[:, None],
                      torch.ones((num_seqs, 1), dtype=torch.bool,
                                 device=block_table.device))
    presence &= valid_mask

    union_counts = presence.sum(dim=1)           # (S,) GPU tensor, no sync

    # Surface present positions first via topk on the 0/1 mask, then pad slots
    # beyond each seq's union with its last valid block so IDs stay in-range.
    sel_pos = torch.topk(presence.int(), k=U, dim=1).indices  # (S, U)
    ar = torch.arange(U, device=block_table.device)[None, :]
    pad_mask = ar >= union_counts[:, None]
    sel_pos = torch.where(pad_mask, last_idx[:, None], sel_pos)

    union_bt = torch.gather(block_table, 1, sel_pos).contiguous()  # (S, U)

    # Per-seq seqused_k from the GPU-side union_counts (no .item() needed).
    new_seqused_k = (union_counts * block_size).to(seqused_k.dtype)
    new_max_seqlen_k = U * block_size  # CPU-side ints only

    if _trace_enabled:
        _record(layer_idx, num_seqs,
                blocks_before=int(blocks_per_seq.max().item()),
                blocks_after=int(union_counts.float().mean().item()),
                tokens_before=int(seqused_k.max().item()),
                tokens_after=new_max_seqlen_k)

    return union_bt, new_seqused_k, new_max_seqlen_k


# ---------------------------------------------------------------------------
# torch.compile acceleration
# ---------------------------------------------------------------------------
# Fuses the ~30 tensor ops into a single compiled graph, eliminating per-op
# Python dispatch overhead across all layers and decode steps.
#  - Skipped under QUEST_TRACE=1: the tracing branch has .item() calls that
#    would break graph capture.
#  - dynamic=True: num_seqs varies across batches; M is static.
if not _trace_enabled:
    quest_select_blocks_union = torch.compile(
        quest_select_blocks_union,
        dynamic=True,
        fullgraph=False,  # allow graph breaks if any stray op can't be compiled
    )