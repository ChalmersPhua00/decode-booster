#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Needle-in-a-haystack (NIAH) quality eval for Quest sparse attention.

Why this exists
---------------
quest_quality_eval.py reports n=1 hits on repeated-filler text with a strict
substring matcher. That cannot distinguish a real quality regression from
noise. This harness fixes the three flaws:

  1. Depth sweep — the needle is placed at many depths (default 11: ~0%..100%
     of context). Recall becomes a curve over N placements, so "per-head got
     one needle" turns into "per-head recovers X% across 11 placements".
  2. Varied haystack — filler is sampled from a pool of distinct sentences,
     so consecutive KV blocks have genuinely different K min/max bounding
     boxes. Repeated-identical text is the pathological worst case for ANY
     bounding-box selector and is not representative of real long context.
  3. Robust matching — the needle is a unique alphanumeric code; matching
     strips non-alphanumerics and lowercases, so "ZEPHYR-99", "zephyr 99",
     and "ZEPHYR99" all count as hits. No more 12-vs-twelve false negatives.

Determinism: prompts are seeded per depth, so dense / per-seq / per-head all
see byte-identical inputs — the comparison is apples to apples.

Single-GPU workflow (run each server in turn, collect into its own JSON):

    python benchmarks/quest_niah_eval.py collect --url http://localhost:8000 \
        --model /path/to/model --label dense --out niah_dense.json \
        --context-length 110000

    # restart server in per-seq Quest mode -> niah_perseq.json
    # restart server in per-head Quest mode (QUEST_PER_HEAD=1) -> niah_perhead.json

    python benchmarks/quest_niah_eval.py compare \
        --files niah_dense.json niah_perseq.json niah_perhead.json
"""

import argparse
import json
import re
import statistics
import time


# ---------------------------------------------------------------------------
# Varied haystack: a pool of distinct sentences across unrelated topics. Mixing
# these gives every KV block a different bounding box (unlike repeated filler).
# ---------------------------------------------------------------------------
SENTENCE_POOL = [
    "The river wound slowly through the valley, carving patient channels in the soft limestone.",
    "Quarterly revenue exceeded projections, driven largely by unexpected growth in the Asian market.",
    "Photosynthesis converts carbon dioxide and water into glucose using energy absorbed from sunlight.",
    "The committee postponed the vote until the following Tuesday after a lengthy procedural dispute.",
    "Migratory terns navigate thousands of kilometres using a combination of stars and magnetic cues.",
    "She tightened the final bolt, wiped her hands, and stepped back to admire the rebuilt engine.",
    "Inflation eased modestly last month, though housing costs remained stubbornly elevated.",
    "The ancient manuscript had survived three fires and two floods before reaching the archive.",
    "Volcanic soil is remarkably fertile, which is why settlements often cluster near active peaks.",
    "He preferred his coffee bitter and black, brewed slowly in a dented steel pot at dawn.",
    "The orchestra tuned in a rising murmur before the conductor lifted her baton for silence.",
    "Tariffs on imported steel rippled through the supply chain within a matter of weeks.",
    "A lattice of frost spread across the window overnight, etching delicate ferns into the glass.",
    "The startup pivoted twice before finding traction with its logistics scheduling product.",
    "Coral reefs host a quarter of all marine species despite covering a tiny fraction of the ocean.",
    "The detective reread the ledger, certain that a single transposed digit hid the whole scheme.",
    "Wind turbines now supply a growing share of the grid during the blustery autumn months.",
    "The recipe called for saffron, but she substituted turmeric and no guest seemed to notice.",
    "Glaciers retreat a little further each summer, exposing rock that has not seen light in millennia.",
    "The negotiation stalled over a single clause concerning intellectual property ownership.",
    "Bees communicate the direction and distance of flowers through an intricate waggle dance.",
    "The bridge swayed gently in the crosswind, exactly as the engineers had calculated it would.",
    "Subscription numbers plateaued, prompting a redesign of the onboarding flow for new users.",
    "The library smelled of old paper and beeswax, a scent he associated with quiet afternoons.",
    "Desert nights drop sharply in temperature once the sand surrenders the day's stored heat.",
    "The algorithm sorted the dataset in milliseconds, but validating the output took all afternoon.",
    "Fishermen read the colour of the morning sky to decide whether to risk the open water.",
    "The museum acquired the sculpture at auction after a bidding war that lasted nineteen minutes.",
    "Mountain passes close early in the season when snowfall outpaces the plows on the switchbacks.",
    "The chemist labelled each vial twice, having once lost a week's work to a smudged marker.",
    "Urban foxes have adapted to traffic patterns, crossing roads with uncanny timing at dusk.",
    "The treaty was signed in a drafty hall beneath portraits of monarchs who had never met.",
    "Compilers translate human-readable code into instructions the processor can execute directly.",
    "The vineyard's south-facing slope ripened grapes a full two weeks ahead of the valley floor.",
    "Auditors flagged the discrepancy, though it turned out to be a rounding artefact in the export.",
    "The lighthouse keeper logged the weather every six hours, a habit unbroken for thirty years.",
    "Seismographs across the region registered the tremor within seconds of the initial slip.",
    "The choir's harmony filled the stone nave, each note lingering in the vaulted ceiling above.",
    "Logistics teams rerouted shipments around the closed port without missing a single deadline.",
    "The botanist pressed each specimen carefully between sheets of blotting paper and cardboard.",
]

# Distinct, unambiguous needle codes — one per depth. Alphanumeric so the
# normalized matcher is exact and false negatives are impossible.
NEEDLE_CODES = [
    "BlueMoon7749", "Zephyr2024", "CrimsonFalcon88", "Quartz5512",
    "EmberVault31", "SilentRook904", "AmberThistle67", "NovaCipher213",
    "IronwoodGate45", "VelvetComet80", "GraniteFox716", "LunarHazel39",
    "CobaltWren528", "MapleSpectre6", "TidalGrove902", "OnyxLantern47",
    "PrismHollow85", "CedarMirage30", "SableQuartz19", "DriftwoodKey64",
]


def estimate_tokens(text: str) -> int:
    return len(text) // 4


def normalize(s: str) -> str:
    """Lowercase and strip everything but a-z0-9 for robust code matching."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def needle_hit(needle: str, output: str) -> bool:
    return normalize(needle) in normalize(output)


def build_prompt(target_tokens: int, depth: float, needle: str, seed: int) -> str:
    """Construct a NIAH prompt: needle inserted at `depth` fraction into varied
    filler totalling ~target_tokens. Deterministic given (target, depth, seed)."""
    import random
    rng = random.Random(seed)

    instruction = (
        "Below is a long document. A special code is hidden somewhere inside "
        "it. Read carefully and report the code exactly.\n\nDOCUMENT:\n"
    )
    question = (
        "\n\nQUESTION: What is the special code hidden in the document above? "
        "Reply with only the code."
    )
    needle_sentence = f" Important note: the special code is {needle}. Remember it well. "

    body_budget = max(0, target_tokens - estimate_tokens(instruction)
                      - estimate_tokens(question) - estimate_tokens(needle_sentence))
    prefix_budget = int(body_budget * depth)

    def fill(n_tokens: int) -> str:
        parts, used = [], 0
        while used < n_tokens:
            s = rng.choice(SENTENCE_POOL)
            parts.append(s)
            used += estimate_tokens(s) + 1
        return " ".join(parts)

    prefix = fill(prefix_budget)
    suffix = fill(body_budget - prefix_budget)
    return instruction + prefix + needle_sentence + suffix + question


def query(url: str, model: str, prompt: str, max_tokens: int) -> tuple[str, float]:
    """Non-streaming chat completion. Returns (text, elapsed_s). Raises on HTTP error."""
    import requests  # imported here so the matcher/prompt logic is testable without it
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }
    t0 = time.perf_counter()
    resp = requests.post(f"{url}/v1/chat/completions", json=payload, timeout=600)
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"]
    return text, time.perf_counter() - t0


def cmd_collect(args) -> None:
    depths = [i / (args.depths - 1) for i in range(args.depths)] if args.depths > 1 else [0.5]

    print(f"\n{'='*70}")
    print(f"  NIAH collect — {args.label.upper()}")
    print(f"  Server : {args.url}")
    print(f"  Context: ~{args.context_length:,} tokens   Depths: {args.depths}")
    print(f"{'='*70}\n")
    print(f"{'Depth':>7}  {'Needle':>16}  {'Hit':>4}  Output")
    print("-" * 70)

    records = []
    hits = 0
    for i, d in enumerate(depths):
        needle = NEEDLE_CODES[i % len(NEEDLE_CODES)]
        prompt = build_prompt(args.context_length, d, needle, seed=1000 + i)
        try:
            text, elapsed = query(args.url, args.model, prompt, args.max_tokens)
            hit = needle_hit(needle, text)
        except Exception as e:
            print(f"{d*100:6.0f}%  {needle:>16}  ERR   {e}")
            records.append({"depth": d, "needle": needle, "output": "",
                            "hit": False, "error": str(e)})
            continue
        hits += int(hit)
        flag = "✓" if hit else "✗"
        snippet = text.strip().replace("\n", " ")[:60]
        print(f"{d*100:6.0f}%  {needle:>16}  {flag:>4}  {snippet}")
        records.append({"depth": d, "needle": needle, "output": text.strip(),
                        "hit": hit, "error": ""})

    n = len([r for r in records if not r["error"]])
    recall = hits / n if n else 0.0
    print("-" * 70)
    print(f"Recall: {hits}/{n} = {recall:.0%}")

    with open(args.out, "w") as f:
        json.dump({"label": args.label, "context_length": args.context_length,
                   "records": records}, f, indent=2)
    print(f"Saved to {args.out}")


def _depth_pct(d: float) -> str:
    return f"{d*100:.0f}%"


def cmd_compare(args) -> None:
    runs = []
    for path in args.files:
        with open(path) as f:
            runs.append(json.load(f))

    labels = [r["label"] for r in runs]
    # depth -> {label: hit}
    by_depth: dict[float, dict[str, bool]] = {}
    for r in runs:
        for rec in r["records"]:
            by_depth.setdefault(round(rec["depth"], 4), {})[r["label"]] = rec["hit"]
    depths = sorted(by_depth)

    print(f"\n{'='*72}")
    print(f"  NIAH recall by depth  (context ~{runs[0].get('context_length','?'):,} tokens)")
    print(f"{'='*72}")
    hdr = f"{'Depth':>7}  " + "  ".join(f"{l[:10]:>10}" for l in labels)
    print(hdr)
    print("-" * len(hdr))
    for d in depths:
        row = by_depth[d]
        cells = []
        for l in labels:
            v = row.get(l)
            cells.append(f"{'  ✓' if v else ('  ✗' if v is False else '  -'):>10}")
        print(f"{_depth_pct(d):>7}  " + "  ".join(cells))

    print("-" * len(hdr))
    overall = []
    for l in labels:
        hs = [by_depth[d].get(l) for d in depths if by_depth[d].get(l) is not None]
        overall.append(sum(1 for h in hs if h) / len(hs) if hs else 0.0)
    print(f"{'TOTAL':>7}  " + "  ".join(f"{o*100:>9.0f}%" for o in overall))

    # Positional breakdown: early / mid / late thirds.
    print(f"\n{'Region':>7}  " + "  ".join(f"{l[:10]:>10}" for l in labels))
    for name, lo, hi in [("early", 0.0, 0.34), ("mid", 0.34, 0.67), ("late", 0.67, 1.01)]:
        ds = [d for d in depths if lo <= d < hi]
        cells = []
        for l in labels:
            hs = [by_depth[d].get(l) for d in ds if by_depth[d].get(l) is not None]
            cells.append(f"{(sum(1 for h in hs if h)/len(hs)*100) if hs else 0:>9.0f}%")
        print(f"{name:>7}  " + "  ".join(cells))
    print(f"{'='*72}")

    if len(labels) >= 2:
        print("\nReading: compare the Quest/union columns against dense. A recall "
              "gain concentrated in the mid-band is the signal to watch — that is "
              "where sparse selection was failing.")


def _longest_needle_prefix(needle: str, output: str) -> int:
    """Length of the longest PREFIX of the needle that appears in output
    (normalized). High value on a miss => the model located the needle block
    but failed to emit the full code (partial recovery), vs never finding it."""
    n = normalize(needle)
    o = normalize(output)
    for L in range(len(n), 0, -1):
        if n[:L] in o:
            return L
    return 0


def cmd_failtype(args) -> None:
    """Classify each MISS as partial-recovery vs total-miss, from a saved JSON.

    partial = emitted >= --partial-frac of the needle's length (found the block,
              dropped it mid-code -> selection INSTABILITY across decode steps)
    total   = barely any prefix (block never located -> selection RECALL).
    The split tells you whether to stabilize selection or grow budget/scoring.
    """
    with open(args.file) as f:
        run = json.load(f)
    recs = run["records"]
    print(f"\n{'='*72}")
    print(f"  Failure analysis — {run['label'].upper()}  "
          f"(context ~{run.get('context_length','?'):,})")
    print(f"{'='*72}")
    print(f"{'Depth':>6}  {'Needle':>16}  {'Hit':>4}  {'Prefix':>9}  {'Class':>10}")
    print("-" * 72)
    n_hit = n_partial = n_total = 0
    for r in recs:
        if r.get("error"):
            continue
        needle, out = r["needle"], r["output"]
        pref = _longest_needle_prefix(needle, out)
        nlen = len(normalize(needle))
        frac = pref / nlen if nlen else 0.0
        if r["hit"]:
            cls = "HIT"; n_hit += 1
        elif frac >= args.partial_frac:
            cls = "partial"; n_partial += 1
        else:
            cls = "total-miss"; n_total += 1
        print(f"{r['depth']*100:5.0f}%  {needle:>16}  {'✓' if r['hit'] else '✗':>4}  "
              f"{pref:>2}/{nlen:<2}({frac*100:3.0f}%)  {cls:>10}")
    misses = n_partial + n_total
    print("-" * 72)
    print(f"hits: {n_hit}   misses: {misses}  (partial: {n_partial}, total: {n_total})")
    if misses:
        pp = n_partial / misses * 100
        print(f"\nOf misses, {pp:.0f}% are PARTIAL (found block, dropped mid-code).")
        if pp >= 60:
            print("=> Dominant failure: selection INSTABILITY across decode steps")
            print("   (sticky blocks / union-over-a-window), NOT budget.")
        elif pp <= 30:
            print("=> Dominant failure: selection RECALL (block never found)")
            print("   (larger budget / better scoring); stability won't help.")
        else:
            print("=> Mixed: both instability and recall contribute.")
    print(f"{'='*72}")


def main() -> None:
    p = argparse.ArgumentParser(description="Quest NIAH quality eval",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="Run depth sweep against one server")
    c.add_argument("--url", default="http://localhost:8000")
    c.add_argument("--model", required=True)
    c.add_argument("--label", required=True, help="dense | perseq | perhead")
    c.add_argument("--out", required=True)
    c.add_argument("--context-length", type=int, default=110000)
    c.add_argument("--depths", type=int, default=11,
                   help="Number of needle depths from 0%% to 100%% (default 11)")
    c.add_argument("--max-tokens", type=int, default=40)

    cmp = sub.add_parser("compare", help="Compare recall-by-depth across runs")
    cmp.add_argument("--files", nargs="+", required=True,
                     help="2+ JSONs from collect (e.g. dense, quest, union64)")

    ft = sub.add_parser("failtype",
                        help="Classify misses as partial-recovery vs total-miss")
    ft.add_argument("--file", required=True, help="A JSON from collect")
    ft.add_argument("--partial-frac", type=float, default=0.5,
                    help="Min needle-prefix fraction to count as partial (default 0.5)")

    args = p.parse_args()
    if args.cmd == "collect":
        cmd_collect(args)
    elif args.cmd == "compare":
        cmd_compare(args)
    elif args.cmd == "failtype":
        cmd_failtype(args)


if __name__ == "__main__":
    main()