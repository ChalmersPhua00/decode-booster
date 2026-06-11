# decode-booster
A modification of vLLM v0.12.0 that leverages SOTA techniques exploiting KV-cache attention sparsity for faster decoding.

**Relevance-driven sparse KV-cache attention on vLLM v0.12.0**

DecoderBooster modifies vLLM's native paged-KV FlashAttention decode path to skip irrelevant KV cache blocks at each decode step, using compact per-block bounding-box metadata to score relevance without loading the KV data itself. The result is fewer tokens processed by FlashAttention per decode step, translating to lower decode latency for long-context sequences.

---

## Background and Motivation

Autoregressive LLM decoding is bounded by the cost of attending over the full KV cache, which grows linearly with context length. At 100K+ token contexts, FlashAttention reads gigabytes of KV data per decode step that the output token barely depends on. The central observation is that **attention is sparse in practice** — each query concentrates heavily on a small fraction of past positions.

This project exploits that sparsity at the **block** (page) granularity of vLLM's KV cache, guided by three recent works:

| Paper | Key idea used |
|---|---|
| **Quest** (arXiv:2406.10774) | Per-block K min/max bounding boxes as scoring metadata |
| **LServe** (arXiv:2502.14866) | CPU–GPU sync elimination and selection overhead reduction |
| **Twilight** (arXiv:2502.02770) | Adaptive top-p block budgeting instead of a fixed page budget |

---

## Our implementation of Twilight's adaptive top-p selection

Instead of a fixed per-sequence block budget, selection uses a **nucleus (top-p) approach** per KV head:

1. Given that all blocks now have a score, normally we would select top-k blocks of the highest score.
2. But here we sum the scores of all the blocks, then use it to normalize each block score.
3. Sort and select the blocks with the highest normalized scores until the cumulative mass reaches `score_threshold` τ.

This adapts the selected block count to the actual score distribution:
-sharp attention (e.g., retrieval of a specific fact) selects fewer blocks
-diffuse attention (e.g., summarisation) selects more blocks.

---

## Union of Per-Head Selections (Original Contribution)

vLLM's `flash_attn_varlen_func` accepts **one shared block_table per sequence** — there is no per-head block_table in the API. Alternative approaches either:
- Pool block scores across all heads before selecting (per-seq), losing per-head specialisation.
- Require batch_size=1 and a patched kernel (sparse-frontier's per-head approach).

This project introduces a third option: **union of per-head selections into one shared block_table**. Each KV head independently selects its top-p blocks. The per-head keep-sets are OR'd together into a single presence mask. A block that any head needs is therefore available to all heads. The union block_table is then passed to FlashAttention as normal. 

---

## Performance Optimizations

### 1. `torch.compile` on the Union Path

The ~30 PyTorch ops in `quest_select_blocks_union` — gather, clamp, sum, sort, cumsum, scatter, topk, gather — are fused into a single compiled CUDA graph at server startup.

### 2. Selection Amortisation (`selector_update_interval`)

Consecutive decode tokens attend to nearly identical blocks (temporal locality). The block selection can be reused across N steps rather than recomputed every step.

---

## Configuration

All options live in `QuestConfig` (`vllm/config/quest.py`), passed as `--quest-config` JSON at server launch.

| Field | Type | Default | Description |
|---|---|---|---|
| `score_threshold` | float | 0.9 | Top-p τ in (0,1). Higher = more blocks kept (closer to dense). |
| `skip_layers` | list[int] | [0, 1] | Layers that run dense attention (no sparsification). Early layers have less concentrated patterns. |
| `min_seq_length` | int | 2048 | Sequences shorter than this use dense attention. |
| `selector_update_interval` | int | 1 | Recompute selection every N steps. N=4 typically has negligible quality impact. Union path only. |

---

## Getting Started

```bash
cd decode-booster
python3 -m venv venv_decode-booster
source venv_decode-booster/bin/activate
```
Prerequisites
- CUDA 12.8
- Python 3.12
```bash
pip install --upgrade pip setuptools wheel
pip install torch==2.7.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

---

## Benchmark Reproduction

### `quest_benchmark.py` — Latency & Crossover Analysis

Measures TTFT, decode latency (ms/tok), and throughput vs context length. The crossover point is the context length at which Quest decode latency drops below dense.

```bash
# Dense server sweep
vllm serve <PATH TO MODEL> --port 8000 --max-model-len 131072

python3 benchmarks/quest_benchmark.py sweep \
    --url http://localhost:8000 \
    --model <PATH TO MODEL> \
    --label dense --out sweep_dense.json \
    --lengths 4096 8192 16384 32768 65536 98304 106496 114688 122880 131072 \
    --max-tokens 50 --runs 3

# Modded server sweep
vllm serve <PATH TO MODEL> --port 8000 \
  --compilation-config '{"cudagraph_mode": 1}' \
  --quest-config '{"score_threshold": 0.15, "skip_layers": [0,1], "min_seq_length": 2048, "selector_update_interval": 4}' \
  --max-model-len 131072

python3 benchmarks/quest_benchmark.py sweep \
    --url http://localhost:8000 \
    --model <PATH TO MODEL> \
    --label mod --out sweep_mod.json \
    --lengths 4096 8192 16384 32768 65536 98304 106496 114688 122880 131072 \
    --max-tokens 50 --runs 3

# Find crossover
python3 benchmarks/quest_benchmark.py crossover --dense sweep_dense.json --quest sweep_mod.json
```

### `quest_niah_eval.py` — Needle-in-a-Haystack Quality

Measures recall across 11 needle depths (0%–100% of context). Uses varied-sentence haystacks (not repeated filler) so each KV block has genuinely different bounding boxes. Needles are unique alphanumeric codes; matching is normalised (case/punctuation insensitive) to eliminate false negatives.

```bash
# Dense server
vllm serve <PATH TO MODEL> --port 8000 --max-model-len 131072

python3 benchmarks/quest_niah_eval.py collect --url http://localhost:8000 \
    --model <PATH TO MODEL> \
    --label dense --out niah_dense.json --context-length 110000 --depths 11

# Modded server
vllm serve <PATH TO MODEL> --port 8000 \
  --compilation-config '{"cudagraph_mode": 1}' \
  --quest-config '{"score_threshold": 0.15, "skip_layers": [0,1], "min_seq_length": 2048, "selector_update_interval": 4}' \
  --max-model-len 131072

python3 benchmarks/quest_niah_eval.py collect --url http://localhost:8000 \
    --model <PATH TO MODEL> \
    --label mod --out niah_mod.json --context-length 110000 --depths 11

# Comparison
python3 benchmarks/quest_niah_eval.py compare --files niah_dense.json niah_mod.json
```

---

## Key Design Decisions and Rationale

**Why union instead of per-seq pooling?**
Per-seq pooling sums block scores across all KV heads before selecting. A block that one head cares about intensely but others ignore will be diluted and may be dropped. The union avoids this: each head independently selects its top-p blocks and the union is taken. This costs some extra FlashAttention work (the union may be slightly larger than what any single head would choose) but improves NIAH recall, particularly for retrieval-style tasks where a single head is responsible for locating the needle.

**Why U = M (full block_table width)?**
Setting U = M (the full pre-allocated block_table width) makes M a static dimension for `torch.compile`, eliminating retracing as context grows. The actual number of blocks attended per sequence is controlled by `seqused_k`, not by U. Padding slots beyond each sequence's `union_counts` are filled with the sequence's last valid block ID (a safe no-op for FlashAttention since `seqused_k` gates how far it reads).

**Why not per-head block_tables?**
vLLM's `flash_attn_varlen_func` API accepts one block_table per sequence, not one per head per sequence. Supporting per-head block_tables would require either batch_size=1 (unacceptable for production) or patching the FlashAttention kernel. The union is the highest-fidelity approximation of per-head selection achievable within the existing API.

**Why are `skip_layers` defaulted to [0, 1]?**
Early transformer layers tend to have broad, diffuse attention patterns that do not benefit from sparsification. They are also the layers least likely to cause quality regressions if left dense. The Quest paper uses this same heuristic.
