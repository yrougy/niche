# Niche — MoE expert cache for llama.cpp on small machines

Niche is the tooling and measurement record for running **large sparse MoE models on
consumer hardware** (dev machine: 15 GiB RAM, GTX 1070 8 GiB) using a fork of
[llama.cpp](https://github.com/ggml-org/llama.cpp) with a **MoE expert cache**:
hot experts are pinned to GPU + locked RAM, cold experts stay in pageable RAM and are
paged on demand, instead of requiring the whole model to be resident.

Fork: **[yrougy/llama-moe-cache](https://github.com/yrougy/llama-moe-cache)**,
branch **`moe-expert-cache-v111`** — the port rebased onto upstream llama.cpp v1.1.1
(as a single commit; the original `moe-expert-cache` branch still tracks upstream
master). This repo holds the installer TUI, calibration and benchmark scripts, the server
configurations, and the full experiment journal — everything except the C++ port itself.

## Quick start

```sh
git clone https://github.com/yrougy/niche.git
niche/tools/niche.sh            # interactive TUI (offline: Textual wheels are vendored)
niche/tools/niche.sh --plain    # same steps as plain text, for ssh/pipes
```

The first run bootstraps `tools/.venv` and installs Textual **offline** from the wheels
vendored in `tools/wheels/` — nothing is downloaded from PyPI. It needs `python3-venv`
on Debian/Ubuntu (`sudo apt install python3.10-venv`); a missing, partial or stale venv
is detected and recreated automatically.

The installer walks through, and reuses anything already present:

1. **Machine checks** — git checkout of the fork, build, RAM, GPU, installed GGUFs.
2. **Build** — clones the fork automatically (branch `moe-expert-cache-v111`) into
   `./llama.cpp` if `$LLAMA` is absent. The clone and the model directory `./models`
   are git-ignored, so nothing nested can pollute or recurse into this repository.
3. **Model** — asks first which model to install: LFM2.5-24B-A2B (the default: the
   fastest of the catalog), Qwen3.6-35B-A3B, Qwen4-35B-A3B, Gemma-4-26B-A4B,
   GLM-4.7-Flash or Inkling-2-Mini, one at a time — the others are never pulled
   alongside. A last choice opens the full
   list of GGUF repos published by unsloth on Hugging Face, each annotated with its size
   range and flagged ⚠ when even its smallest quant is over the machine's RAM budget
   (still selectable, with a confirmation); picked models join the list from then on
   (`tools/models-extra.json`). It then picks the GGUF quant
   that fits the machine: it queries the Hugging Face
   API for real file sizes, computes a budget of `MemTotal − 3 GiB` (the constraint is
   the hot set in RAM, not VRAM), and prefers a quant whose quality step was already
   measured. Downloads resume from `.part`.
4. **Calibration** — `tools/calibrate.sh` measures the cache pin size and bank size for
   the machine and writes `tools/machine-<model>.env`.
5. **Serve** — starts `llama-server` with the measured parameters; you pick the context
   size from annotated choices.

## Models and reference results (15 GiB RAM / GTX 1070)

| Model | Quant | Generation |
|---|---|---|
| [unsloth/LFM2.5-24B-A2B-GGUF](https://huggingface.co/unsloth/LFM2.5-24B-A2B-GGUF) | UD-IQ3_XXS (8.3 GiB) | **47.2 tok/s** (reference config) |
| [unsloth/Qwen3.6-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | UD-IQ2_M | 41.5 tok/s |
| same | UD-Q2_K_XL | 40.3 tok/s |
| same | UD-Q3_K_M | 6.7 tok/s — cliff: hot set no longer fits the RAM budget |
| [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | UD-IQ2_XXS (2 shards, 21.8 GiB) | 32.1 tok/s (measured 05/12 — bank 4864 MiB, hit 99.8 %; 24.0 without cache) |
| [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | UD-IQ2_XXS (Mainline_Support) | 10.1 tok/s (measured 25/11 — bank ceiling 2048, hit 65 %) |
| [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | any (UD) | not benchmarked yet — served by `serve-generic.sh`, calibrate first |
| [unsloth/GLM-4.7-Flash-GGUF](https://huggingface.co/unsloth/GLM-4.7-Flash-GGUF) | any (UD) | not benchmarked yet — served by `serve-generic.sh`, calibrate first (MTP head embedded) |

The cliff at Q3_K_M is why quant selection is machine-adapted: one GiB too much and
throughput collapses by 6×.

**Qwen4 wants an SSD.** Its second GGUF shard is almost entirely the *engram*: a
per-layer n-gram embedding table (160 M rows × 128 values — 11.5 GB at the IQ4_NL
precision bundled with the UD quants). llama.cpp mmaps it and reads rows on demand
(up to 16 scattered random reads per generated token; a 32k-token prefill touches
~1.6 GB of pages), so decoding is bound by the drive's random-read latency rather
than its throughput — a hard disk collapses generation. The table stays out of the
RAM hot set: its pages are file-backed and evictable under memory pressure.

## llama.cpp flags used

From the fork (see its branch for implementation details):

- `--moe-cache-mib N` — expert cache bank size in MiB
- `--moe-cache-pin-mib N` — amount locked (mlock) in RAM
- `--moe-cache-static` — fixed bank instead of adaptive tier
- `--moe-profile FILE` — per-layer expert routing profile measured at runtime

## Layout

```
tools/niche.sh          entry point (TUI bootstrap, offline wheels in tools/wheels)
tools/niche_setup.py    installer engine (checks, models, quant choice, calibration)
tools/niche_tui.py      Textual UI   ·   tools/niche_bridge.py  UI bridge (+ --plain)
tools/setup.sh          headless variant of the same install (no TUI)
tools/calibrate.sh      pin/bank measurement → machine-<model>.env
tools/serve.sh          Qwen server (env overrides: MODEL CTX BANK_OVERRIDE PIN CORS EXTRA…)
tools/serve-lfm.sh      LFM2.5 server
tools/serve-qwen4.sh    Qwen4 server (TAG=qwen4 wrapper around serve-generic.sh; 2-shard GGUF)
tools/serve-generic.sh  any other model (TAG=…; bank from calibration, default 3072 MiB)
tools/try.sh bench.sh   one-shot latency / benchmark harness
tools/machine-lfm.env   measured parameters of the dev machine
WORKLOG.md              full experiment journal (French) — measurements, dead ends, fixes

llama.cpp/  models/     created by the installer next to these tools (git-ignored;
                        on our dev machine they are symlinks to sibling checkouts)
```

## Requirements

Linux, `cmake` ≥ 3.14, `curl`, Python ≥ 3.10 with `python3-venv` (Debian/Ubuntu:
`sudo apt install python3.10-venv`) — the TUI bootstraps `tools/.venv` automatically
and installs Textual offline from `tools/wheels/`. CUDA driver optional,
~10–15 GiB free disk for one model.

## License

MIT — see [LICENSE](LICENSE). The `tools/wheels/` directory vendors
Textual/Rich and dependencies (MIT) for offline installation.
