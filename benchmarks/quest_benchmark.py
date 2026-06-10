#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Quest vs Dense attention benchmark.

Measures Time to First Token (TTFT), mean inter-token decode latency, and
total generation time.  Designed for single-GPU machines where both servers
cannot run at the same time.

Three-step workflow
-------------------
Step 1 — run dense server and collect results:

    vllm serve /path/to/model --port 8000

    python benchmarks/quest_benchmark.py run \
        --url http://localhost:8000 \
        --model /path/to/model \
        --label dense \
        --out dense_results.json

Step 2 — stop dense server, start Quest server, collect results:

    QUEST_TRACE=1 vllm serve /path/to/model --port 8000 \
        --quest-config '{"page_budget": 128, "skip_layers": [0, 1], "min_seq_length": 2048}'

    python benchmarks/quest_benchmark.py run \
        --url http://localhost:8000 \
        --model /path/to/model \
        --label quest \
        --out quest_results.json

Step 3 — compare offline (no server needed):

    python benchmarks/quest_benchmark.py compare \
        --dense dense_results.json \
        --quest quest_results.json

Legacy two-server mode (if you have two GPUs):

    python benchmarks/quest_benchmark.py both \
        --dense-url http://localhost:8000 \
        --quest-url http://localhost:8001 \
        --model /path/to/model
"""

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field

import requests

# ---------------------------------------------------------------------------
# Prompts — each is long enough to exceed min_seq_length=2048 tokens
# (~4 chars/token on average, so 10 000+ chars ensures >2048 tokens)
# ---------------------------------------------------------------------------

LONG_CONTEXT_PROMPTS = [
    # Prompt 1: long document (~16k tokens, ~1024 KV blocks with block_size=16)
    # Quest budget=128 → 12.5% of blocks → ~8x attention reduction
    (
        "You are a helpful assistant. Below is a long technical document. "
        "Read it carefully, then answer the question at the end.\n\n"
        "DOCUMENT:\n"
        + (
            "The transformer architecture, introduced in 'Attention is All You Need' "
            "(Vaswani et al., 2017), revolutionised natural language processing by "
            "replacing recurrent networks with self-attention mechanisms. "
            "Self-attention allows every token in a sequence to attend to every other "
            "token in a single layer, enabling parallelism during training that RNNs "
            "could not achieve. The multi-head variant splits the representation into "
            "multiple subspaces, each attending independently before concatenation.\n"
            "The key-value cache (KV cache) stores the key and value projections for "
            "all previously seen tokens during autoregressive decoding, so they need "
            "not be recomputed. As sequences grow longer, the KV cache grows linearly "
            "in sequence length, consuming significant GPU memory and becoming the "
            "bottleneck for long-context inference.\n"
            "Sparse attention methods address this by attending to only a subset of "
            "past tokens. Quest (Tang et al., 2024) estimates per-block relevance "
            "scores using bounding-box inner products on per-block K min/max metadata, "
            "then selects the top-k most relevant blocks. This compresses the "
            "effective context seen by the attention kernel without retraining.\n"
        ) * 80  # ~16k tokens
        + "\nQUESTION: Summarise the key benefit of the KV cache and its main "
        "limitation for long-context inference in two sentences."
    ),
    # Prompt 2: needle-in-haystack (~16k tokens)
    # Secret fact buried after ~8k tokens of filler
    (
        "The following text contains a hidden fact. Find it and report it.\n\n"
        + ("The quick brown fox jumps over the lazy dog. " * 1800)
        + " *** SECRET FACT: The capital of the moon colony is New Armstrong. *** "
        + ("The quick brown fox jumps over the lazy dog. " * 1800)
        + "\n\nWhat is the secret fact hidden in the text above?"
    ),
    # Prompt 3: multi-step reasoning (~16k tokens)
    (
        "Read the following story and answer the question.\n\n"
        + (
            "Alice worked as a senior engineer at a large AI company. "
            "Every morning she reviewed pull requests, wrote design documents, "
            "and mentored junior engineers. Her manager, Bob, trusted her judgement "
            "completely and gave her autonomy over architectural decisions. "
            "The team was building a new inference engine optimised for long contexts. "
            "They faced the challenge of fitting 100 000-token sequences into GPU memory "
            "while maintaining low latency. Alice proposed using sparse attention with "
            "a page-budget of 128 blocks. Bob approved the plan after a brief review. "
        ) * 130  # ~16k tokens
        + "\n\nQuestion: What did Alice propose to solve the long-context memory problem "
        "and who approved it?"
    ),
]


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

@dataclass
class RequestResult:
    prompt_label: str
    ttft_s: float           # time to first token (seconds)
    decode_latencies_s: list[float] = field(default_factory=list)  # per-token gaps
    total_s: float = 0.0
    num_output_tokens: int = 0
    error: str = ""

    @property
    def mean_decode_latency_ms(self) -> float:
        if not self.decode_latencies_s:
            return 0.0
        return statistics.mean(self.decode_latencies_s) * 1000

    @property
    def throughput_tok_per_s(self) -> float:
        if self.total_s <= 0:
            return 0.0
        return self.num_output_tokens / self.total_s


def stream_request(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> RequestResult:
    """Send one streaming chat-completion request, return timing data."""
    url = f"{base_url}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0.0,
    }

    result = RequestResult(prompt_label="", ttft_s=0.0)
    t_start = time.perf_counter()
    t_last = t_start
    first_token = True

    try:
        with requests.post(url, json=payload, stream=True, timeout=300) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines():
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8")
                if not line.startswith("data: "):
                    continue
                data_str = line[len("data: "):]
                if data_str.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                delta = chunk["choices"][0]["delta"]
                content = delta.get("content", "")
                if not content:
                    continue

                t_now = time.perf_counter()
                if first_token:
                    result.ttft_s = t_now - t_start
                    first_token = False
                else:
                    result.decode_latencies_s.append(t_now - t_last)
                t_last = t_now
                result.num_output_tokens += 1

        result.total_s = time.perf_counter() - t_start
    except Exception as e:
        result.error = str(e)

    return result


def run_suite(
    label: str,
    base_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int,
    runs: int,
) -> dict[str, list[RequestResult]]:
    """Run all prompts `runs` times against one server, return results keyed by prompt index."""
    all_results: dict[str, list[RequestResult]] = {}
    for pi, prompt in enumerate(prompts):
        key = f"prompt_{pi+1}"
        all_results[key] = []
        for run_i in range(runs):
            print(f"  [{label}] {key} run {run_i+1}/{runs} ... ", end="", flush=True)
            r = stream_request(base_url, model, prompt, max_tokens)
            r.prompt_label = key
            if r.error:
                print(f"ERROR: {r.error}")
            else:
                print(
                    f"TTFT={r.ttft_s*1000:.0f}ms  "
                    f"decode={r.mean_decode_latency_ms:.1f}ms/tok  "
                    f"tokens={r.num_output_tokens}"
                )
            all_results[key].append(r)
    return all_results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def summarise(results: dict[str, list[RequestResult]]) -> dict[str, dict]:
    summary = {}
    for key, rs in results.items():
        good = [r for r in rs if not r.error]
        if not good:
            summary[key] = {"error": "all runs failed"}
            continue
        summary[key] = {
            "ttft_mean_ms": statistics.mean(r.ttft_s for r in good) * 1000,
            "ttft_median_ms": statistics.median(r.ttft_s for r in good) * 1000,
            "decode_mean_ms": statistics.mean(r.mean_decode_latency_ms for r in good),
            "throughput_tok_s": statistics.mean(r.throughput_tok_per_s for r in good),
            "runs_ok": len(good),
        }
    return summary


def print_comparison(dense_sum: dict, quest_sum: dict) -> None:
    keys = sorted(set(dense_sum) | set(quest_sum))
    header = f"{'':12} {'Metric':28} {'Dense':>12} {'Quest':>12} {'Speedup':>10}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    metrics = [
        ("ttft_mean_ms",    "TTFT mean (ms)",          True),   # lower=better
        ("ttft_median_ms",  "TTFT median (ms)",         True),
        ("decode_mean_ms",  "Decode latency (ms/tok)",  True),
        ("throughput_tok_s","Throughput (tok/s)",        False),  # higher=better
    ]

    for key in keys:
        d = dense_sum.get(key, {})
        q = quest_sum.get(key, {})
        if "error" in d or "error" in q:
            print(f"  {key:12} (skipped — errors)")
            continue
        first = True
        for metric_key, metric_label, lower_is_better in metrics:
            dv = d.get(metric_key, float("nan"))
            qv = q.get(metric_key, float("nan"))
            if dv and qv:
                if lower_is_better:
                    speedup = dv / qv  # >1 means Quest is faster
                else:
                    speedup = qv / dv
                speedup_str = f"{speedup:.2f}x"
            else:
                speedup_str = "n/a"
            prefix = key if first else ""
            print(f"  {prefix:12} {metric_label:28} {dv:>12.1f} {qv:>12.1f} {speedup_str:>10}")
            first = False
        print()
    print("=" * len(header))
    print("Speedup > 1.0x means Quest is faster.\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _serialise(results: dict) -> dict:
    out = {}
    for k, rs in results.items():
        out[k] = [
            {
                "ttft_s": r.ttft_s,
                "decode_latencies_s": r.decode_latencies_s,
                "total_s": r.total_s,
                "num_output_tokens": r.num_output_tokens,
                "error": r.error,
            }
            for r in rs
        ]
    return out


def cmd_run(args) -> None:
    """Run benchmark against a single server and save results to JSON."""
    prompts = LONG_CONTEXT_PROMPTS
    if args.prompts:
        prompts = prompts[: args.prompts]

    for i, p in enumerate(prompts):
        print(f"Prompt {i+1}: ~{len(p)//4} tokens")

    print(f"\n{'='*60}")
    print(f"Server : {args.url}")
    print(f"Label  : {args.label}")
    print(f"Model  : {args.model}")
    print(f"Tokens : {args.max_tokens}  Runs/prompt: {args.runs}")
    print(f"{'='*60}\n")

    results = run_suite(
        args.label.upper(), args.url, args.model, prompts, args.max_tokens, args.runs
    )

    payload = {
        "label": args.label,
        "results": _serialise(results),
        "summary": summarise(results),
    }
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nResults saved to {args.out}")
    if args.label.lower() == "quest":
        print("Quest trace: /tmp/quest_trace.csv  (if QUEST_TRACE=1 was set)")


def make_prompt_at_length(target_tokens: int) -> str:
    """Build a single filler prompt targeting roughly `target_tokens` tokens.

    Uses a ~200-char paragraph (~50 tokens) as the repeating unit.
    Appends a short question so the model always has something to answer.
    """
    unit = (
        "The transformer architecture relies on self-attention to relate every "
        "token to every other token in a sequence. The key-value cache stores "
        "past token representations, growing linearly with sequence length. "
        "Sparse attention methods such as Quest reduce this cost. "
    )
    tokens_per_unit = max(1, len(unit) // 4)
    prefix = "Read the following document carefully.\n\nDOCUMENT:\n"
    suffix = "\n\nQUESTION: Summarise the above in one sentence."
    overhead = (len(prefix) + len(suffix)) // 4
    repeats = max(1, (target_tokens - overhead) // tokens_per_unit)
    return prefix + unit * repeats + suffix


def cmd_sweep(args) -> None:
    """Sweep over a range of context lengths, print decode latency at each."""
    lengths = args.lengths  # list of ints, e.g. [4096, 8192, 16384, ...]

    print(f"\n{'='*70}")
    print(f"Server : {args.url}   Label : {args.label.upper()}")
    print(f"Context lengths : {lengths}")
    print(f"Max output tokens: {args.max_tokens}   Runs/length: {args.runs}")
    print(f"{'='*70}\n")
    print(f"{'Context':>10}  {'KV blocks':>10}  {'TTFT (ms)':>12}  {'Decode (ms/tok)':>16}  {'Tput (tok/s)':>13}")
    print("-" * 70)

    rows = []
    for tgt in lengths:
        prompt = make_prompt_at_length(tgt)
        actual_est = len(prompt) // 4
        kv_blocks = actual_est // args.block_size

        results = []
        for _ in range(args.runs):
            r = stream_request(args.url, args.model, prompt, args.max_tokens)
            results.append(r)

        valid = [r for r in results if not r.error]
        if not valid:
            print(f"{actual_est:>10}  {kv_blocks:>10}  {'ERROR':>12}  {'':>16}  {'':>13}")
            continue

        ttft_ms   = statistics.mean(r.ttft_s for r in valid) * 1000
        dec_ms    = statistics.mean(r.mean_decode_latency_ms for r in valid)
        tput      = statistics.mean(r.throughput_tok_per_s for r in valid)
        rows.append({"tokens": actual_est, "kv_blocks": kv_blocks,
                     "ttft_ms": ttft_ms, "decode_ms": dec_ms, "tput": tput})
        print(f"{actual_est:>10,}  {kv_blocks:>10,}  {ttft_ms:>12.1f}  {dec_ms:>16.2f}  {tput:>13.1f}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"label": args.label, "rows": rows}, f, indent=2)
        print(f"\nSweep results saved to {args.out}")


def cmd_crossover(args) -> None:
    """Compare two sweep JSONs (dense vs quest) and print crossover table."""
    with open(args.dense) as f:
        dense = json.load(f)
    with open(args.quest) as f:
        quest = json.load(f)

    d_rows = {r["tokens"]: r for r in dense["rows"]}
    q_rows = {r["tokens"]: r for r in quest["rows"]}
    all_lengths = sorted(set(d_rows) | set(q_rows))

    print(f"\n{'='*80}")
    print(f"  Crossover analysis — Dense vs Quest decode latency")
    print(f"{'='*80}")
    print(f"{'Context':>10}  {'KV blocks':>10}  {'Dense (ms/tok)':>15}  {'Quest (ms/tok)':>15}  {'Speedup':>9}  {'Winner':>7}")
    print("-" * 80)
    for toks in all_lengths:
        d = d_rows.get(toks)
        q = q_rows.get(toks)
        if not d or not q:
            continue
        speedup = d["decode_ms"] / q["decode_ms"]
        winner = "QUEST" if speedup > 1.0 else "dense"
        marker = " <-- crossover" if abs(speedup - 1.0) < 0.05 else ""
        print(f"{toks:>10,}  {d['kv_blocks']:>10,}  {d['decode_ms']:>15.2f}  "
              f"{q['decode_ms']:>15.2f}  {speedup:>8.2f}x  {winner:>7}{marker}")
    print(f"{'='*80}")


def cmd_compare(args) -> None:
    """Load two saved JSON result files and print a side-by-side comparison."""
    with open(args.dense) as f:
        dense_payload = json.load(f)
    with open(args.quest) as f:
        quest_payload = json.load(f)

    dense_sum = dense_payload["summary"]
    quest_sum = quest_payload["summary"]
    print_comparison(dense_sum, quest_sum)


def cmd_both(args) -> None:
    """Legacy two-server mode for machines with multiple GPUs."""
    prompts = LONG_CONTEXT_PROMPTS
    if args.prompts:
        prompts = prompts[: args.prompts]

    for i, p in enumerate(prompts):
        print(f"Prompt {i+1}: ~{len(p)//4} tokens")

    print(f"\n{'='*60}")
    print(f"Dense : {args.dense_url}  |  Quest : {args.quest_url}")
    print(f"{'='*60}\n")

    print("--- Dense runs ---")
    dense_results = run_suite(
        "DENSE", args.dense_url, args.model, prompts, args.max_tokens, args.runs
    )
    print("\n--- Quest runs ---")
    quest_results = run_suite(
        "QUEST", args.quest_url, args.model, prompts, args.max_tokens, args.runs
    )

    print_comparison(summarise(dense_results), summarise(quest_results))

    if args.results_json:
        with open(args.results_json, "w") as f:
            json.dump(
                {"dense": _serialise(dense_results), "quest": _serialise(quest_results)},
                f, indent=2,
            )
        print(f"Raw results written to {args.results_json}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quest vs Dense benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # ── run ──────────────────────────────────────────────────────────────────
    p_run = sub.add_parser("run", help="Benchmark a single server and save results")
    p_run.add_argument("--url", default="http://localhost:8000")
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--label", default="dense",
                       help="Tag for this run: 'dense' or 'quest'")
    p_run.add_argument("--out", required=True, help="Output JSON file path")
    p_run.add_argument("--max-tokens", type=int, default=200)
    p_run.add_argument("--runs", type=int, default=3)
    p_run.add_argument("--prompts", type=int, default=None,
                       help="Use only first N prompts (default: all 3)")

    # ── sweep ─────────────────────────────────────────────────────────────────
    p_sw = sub.add_parser("sweep", help="Decode latency vs context length for one server")
    p_sw.add_argument("--url", default="http://localhost:8000")
    p_sw.add_argument("--model", required=True)
    p_sw.add_argument("--label", required=True, help="'dense' or 'quest'")
    p_sw.add_argument("--out", required=True, help="Output JSON file path")
    p_sw.add_argument(
        "--lengths", type=int, nargs="+",
        default=[4096, 8192, 16384, 32768, 65536, 98304],
        help="Target context lengths in tokens",
    )
    p_sw.add_argument("--block-size", type=int, default=16,
                      help="KV cache block size (default 16)")
    p_sw.add_argument("--max-tokens", type=int, default=50,
                      help="Output tokens per request (keep small to isolate decode latency)")
    p_sw.add_argument("--runs", type=int, default=3)

    # ── crossover ─────────────────────────────────────────────────────────────
    p_co = sub.add_parser("crossover", help="Compare two sweep JSONs to find crossover")
    p_co.add_argument("--dense", required=True, help="JSON from dense sweep")
    p_co.add_argument("--quest", required=True, help="JSON from quest sweep")

    # ── compare ──────────────────────────────────────────────────────────────
    p_cmp = sub.add_parser("compare", help="Compare two saved result JSONs")
    p_cmp.add_argument("--dense", required=True, help="JSON from dense run")
    p_cmp.add_argument("--quest", required=True, help="JSON from quest run")

    # ── both (legacy) ────────────────────────────────────────────────────────
    p_both = sub.add_parser("both", help="Two-server mode (requires 2 GPUs)")
    p_both.add_argument("--dense-url", default="http://localhost:8000")
    p_both.add_argument("--quest-url", default="http://localhost:8001")
    p_both.add_argument("--model", required=True)
    p_both.add_argument("--max-tokens", type=int, default=200)
    p_both.add_argument("--runs", type=int, default=3)
    p_both.add_argument("--prompts", type=int, default=None)
    p_both.add_argument("--results-json", default=None)

    args = parser.parse_args()

    if args.cmd == "run":
        cmd_run(args)
    elif args.cmd == "sweep":
        cmd_sweep(args)
    elif args.cmd == "crossover":
        cmd_crossover(args)
    elif args.cmd == "compare":
        cmd_compare(args)
    elif args.cmd == "both":
        cmd_both(args)


if __name__ == "__main__":
    main()