#!/usr/bin/env python3
"""ngram_profile.py — offline simulation of Qwen4 PLE n-gram row accesses.

Replicates the hash of llm_graph_input_qwen4exp_ple::set_input (qwen4exp.cpp:1344-1370)
and computes access statistics: distinct rows/pages, reuse distance, coverage curves
for a page-cache or mlock budget. Rows are 72 B (IQ4_NL, 128 values), pages 4 KiB.

Input: a JSON file {"texts": {"name": [token_ids, ...], ...}} or --synthetic N MODE.
Modes: random (uniform over a vocab), markov (repeats recent tokens, mimics generated text).
"""
import argparse, json, sys

NGRAM = 3
PER_GRAM = 8
N_HEADS = NGRAM - 1 + PER_GRAM * (NGRAM - 1)  # n=2..3 -> 8+8 = 16
HEAD_OFFSETS = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]
HEAD_VOCAB = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
              10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
MULT = [23703573157769, 20109073645365, 8052911324071]
EOS = 248044
VOCAB = 248064  # approx; only used by synthetic generators
ROW_BYTES = 72
PAGE = 4096
ROWS_PER_PAGE = PAGE // ROW_BYTES  # 56


def rows_of_token(tokens, i):
    """16 row indices for token i, mirroring set_input() incl. the EOS window cut."""
    ctx = [tokens[i]]
    cut = False
    for s in range(1, NGRAM):
        t = tokens[i - s] if i - s >= 0 else -1
        cut = cut or t < 0 or t == EOS
        ctx.append(EOS if cut else t)
    rows = []
    for n in range(2, NGRAM + 1):
        mixed = (ctx[0] * MULT[0]) & 0xFFFFFFFFFFFFFFFF
        for j in range(1, n):
            mixed ^= (ctx[j] * MULT[j]) & 0xFFFFFFFFFFFFFFFF
        base = (n - 2) * PER_GRAM
        for g in range(PER_GRAM):
            h = base + g
            rows.append(mixed % HEAD_VOCAB[h] + HEAD_OFFSETS[h])
    return rows


def page_of(row):
    return (row * ROW_BYTES) // PAGE


def analyze(name, tokens):
    n = len(tokens)
    if n == 0:
        return
    access = 0
    distinct_rows = set()
    distinct_pages = set()
    page_first = {}   # page -> first access index
    page_last = {}    # page -> last access index
    reuse_dist = []   # in accesses, for repeated page hits
    for i in range(n):
        for r in rows_of_token(tokens, i):
            p = page_of(r)
            access += 1
            distinct_rows.add(r)
            if p in page_last:
                reuse_dist.append(access - page_last[p])
            page_first.setdefault(p, access)
            page_last[p] = access
            distinct_pages.add(p)
    # coverage: top-K most frequently accessed pages cover what share of accesses
    freq = {}
    for i in range(n):
        for r in rows_of_token(tokens, i):
            p = page_of(r)
            freq[p] = freq.get(p, 0) + 1
    top = sorted(freq.values(), reverse=True)
    total = sum(top)
    lines = [f"== {name}: {n} tokens, {access} row accesses, {len(distinct_rows)} distinct rows, "
             f"{len(distinct_pages)} distinct pages ({len(distinct_pages) * PAGE / 2**20:.1f} MiB of pages)"]
    if reuse_dist:
        reuse_dist.sort()
        med = reuse_dist[len(reuse_dist) // 2]
        lines.append(f"   repeated-page hits: {len(reuse_dist)}/{access} ({100 * len(reuse_dist) / access:.1f}%), "
                     f"reuse distance median {med} accesses, p90 {reuse_dist[int(len(reuse_dist) * 0.9)]}")
    for K in (1024, 16384, 65536, 262144, 1048576):
        if K >= len(top):
            break
        cov = sum(top[:K]) / total
        lines.append(f"   top {K:>8} pages ({K * PAGE / 2**20:6.0f} MiB) cover {100 * cov:5.1f}% of accesses")
    cov = 1.0
    lines.append(f"   all {len(top)} pages cover 100.0% ({len(top) * PAGE / 2**20:.0f} MiB)")
    print("\n".join(lines), flush=True)
    return {"name": name, "tokens": n, "access": access, "distinct_pages": len(distinct_pages),
            "top": top[:1048576]}


def synthetic(n, mode, seed=42):
    import random
    rng = random.Random(seed)
    tokens = []
    recent = []
    for i in range(n):
        if mode == "markov" and recent and rng.random() < 0.4:
            tokens.append(rng.choice(recent[-8:]))  # repetitive generated text
        else:
            tokens.append(rng.randrange(VOCAB))
        recent.append(tokens[-1])
        if len(recent) > 64:
            recent.pop(0)
    return tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens-json", help='{"name": [ids...], ...}')
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--mode", default="markov", choices=["random", "markov"])
    args = ap.parse_args()
    if args.tokens_json:
        data = json.load(open(args.tokens_json))
        for name, toks in data.items():
            analyze(name, toks)
    elif args.synthetic:
        analyze(f"synthetic-{args.mode}", synthetic(args.synthetic, args.mode))


if __name__ == "__main__":
    main()