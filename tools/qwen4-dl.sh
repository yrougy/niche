#!/bin/bash
# qwen4-dl.sh — télécharge les 2 shards de Qwen4-35B-A3B-UD-IQ2_XXS (reprise .part auto)
set -u
DIR=/ssd/niche/models/Qwen4-35B-A3B-UD-IQ2_XXS
BASE="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS"
mkdir -p "$DIR"
dl() {  # $1=fichier $2=taille attendue
    local f=$1 sz=$2 part="$DIR/$1.part" now
    if [ -f "$DIR/$f" ] && [ "$(stat -c %s "$DIR/$f")" = "$sz" ]; then
        echo "OK déjà en place: $f"; return 0
    fi
    echo "== $f (attendu $sz octets)"
    for attempt in 1 2 3; do
        curl -sL -C - --retry 5 --retry-delay 3 --speed-limit 1048576 --speed-time 30 -o "$part" "$BASE/$f"
        now=$(stat -c %s "$part" 2>/dev/null || echo 0)
        if [ "$now" -ge "$sz" ]; then mv "$part" "$DIR/$f"; echo "OK: $f ($now octets)"; return 0; fi
        echo "  tentative $attempt: $now/$sz — reprise dans 5 s"
        sleep 5
    done
    echo "ECHEC: $f"; return 1
}
dl Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf 11876524128 || exit 1
dl Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf 11520258240 || exit 1
echo DOWNLOAD-DONE