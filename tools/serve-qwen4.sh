#!/bin/bash
# serve-qwen4.sh — llama-server Qwen4-35B-A3B avec le cache MoE par expert (TAG=qwen4,
# tout le réglage vit dans serve-generic.sh : env exporté > settings-qwen4.env > machine-qwen4.env).
# GGUF 2 shards : MODEL = le shard 00001 (llama.cpp résout son frère dans le même répertoire).
# Config mesurée 2026-12-05 (VRAM 8 GiB / RAM 15 GiB, calibrate.sh qwen4) :
#   bank 4864 MiB @ CTX 8192 → tg 32.1 / pp 539.5 / hit 99.8 % ; plafond 5888 (6144 = OOM) ;
#   KV ≈ 121 MiB/8k tokens — le bank fond au-delà du contexte de référence (géré par serve-generic).
# Tête MTP native (nextn) → SPEC=draft-mtp par défaut ; SPEC=none pour désactiver.
# Ctrl-C pour arrêter (les compteurs --moe-stats se flushent).
set -u
HERE=${HERE:-$(cd "$(dirname "$0")/.." && pwd)}
export TAG=qwen4
exec "$HERE/tools/serve-generic.sh"