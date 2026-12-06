#!/bin/bash
# calibrate.sh — mesure les paramètres du port cache-MoE pour un couple (machine, modèle).
# Usage : tools/calibrate.sh TAG CHEMIN_ABSOLU_GGUF
#   ex : tools/calibrate.sh lfm /data/models/unsloth/LFM2.5-24B-A2B-UD-IQ3_XXS.gguf
# Produit :
#   tools/prof-<TAG>.csv     profil de routage complet (config off, sans cache)
#   tools/machine-<TAG>.env  paramètres machine (sourceés par serve.sh / serve-lfm.sh) :
#     MODEL PROFILE PIN THREADS BANK_MAX BANK_BEST CTX_REF KV_MIB_PER_8K OFF_TG BEST_TG BEST_PP BEST_HIT
#     + par contexte calibré (CTX_LIST) : BANK_MAX_<K>K BANK_BEST_<K>K BEST_TG_<K>K  (K = ctx/1024,
#     ex. _32K pour 32768) — plafond et bank optimal MESURÉS à ce ctx ; serve-generic.sh les
#     utilise tels quels au ctx calibré, sinon il extrapolie la pente KV depuis CTX_REF.
#     MODEL_IS_MOE / MODEL_HAS_NEXTN (sonde GGUF : un modèle dense, ex. Gemma-4 12B, n'a ni profil
#     ni bank — seul le off baseline et la pente KV sont mesurés ; serve-generic.sh le sert sans cache)
#   Chaque ligne est VAR=${VAR:-valeur} : une variable déjà exportée a la priorité.
# Env : CTX (8192) CTX_LIST ("8192 32768 65536 131072" — la calibration principale tourne à CTX,
#       les autres ctx de la liste sont calibrés ensuite ; mettre CTX_LIST="8192" pour l'ancien
#       comportement mono-ctx) PP_N (2048) TG_N (256) PP_N_PROBE (1024) TG_N_PROBE (128)
#       THREADS (nproc) PIN (auto : min(1990, RLIMIT_MEMLOCK − 16 MiB))   SKIP_PROFILE (0)   VERIFY_CEILING (1)
# Déroulé : faits machine → bench off (baseline) → profil → recherche du plafond de bank VRAM
# (doublage puis recherche binaire, OOM détecté dans le log serveur) → mesure tg/pp/hit par paliers
# → meilleur bank → calibration par ctx de CTX_LIST (plafond prédit par la pente KV puis recherché
# localement, + paliers tg/pp/hit) → machine-<TAG>.env. ~10-20 min + ~10-15 min par ctx additionnel.
set -u

HERE=${HERE:-$(cd "$(dirname "$0")/.." && pwd)}
LLAMA=$(realpath -m "${LLAMA:-$HERE/llama.cpp}")   # absolu : bench.sh cd dans $LLAMA
BIN=$LLAMA/build/bin/llama-server

fail() { echo "error: $*" >&2; exit 1; }
TAG=${1:?TAG requis (ex. qwen, lfm)}
MODEL=${2:?chemin absolu du GGUF requis}
case "$MODEL" in
    /*) ;;
    *) fail "MODEL must be an ABSOLUTE PATH: the server is launched from $LLAMA and does not resolve relative paths (static otherwise silently falls back to LRU, no visible warn)" ;;
esac
[ -f "$MODEL" ] || fail "model $MODEL missing"
[ -x "$BIN" ] || fail "binary $BIN missing — tools/setup.sh builds the port"
. "$HERE/tools/cache_gen.sh" "$BIN"
if [ "$MOE_GEN" = up ]; then SKIP_PROFILE=1; echo "note: cache amont (SLRU) — pas de profil de routage (SKIP_PROFILE=1 implicite)"; fi

# sonde d'architecture sur le GGUF : un modèle dense n'a ni bank à dimensionner ni profil à
# bâtir. Manuel : IS_MOE=0|1 IS_NEXTN=0|1.
if [ -z "${IS_MOE:-}" ] || [ -z "${IS_NEXTN:-}" ]; then
    FL=$(python3 "$HERE/tools/gguf_meta.py" --flags "$MODEL") || fail "gguf probe failed on $MODEL"
    [ -n "$FL" ] || fail "empty gguf probe on $MODEL"
    eval "$FL"
fi
HAS_MOE=${IS_MOE:-${MOE:-1}}; HAS_NEXTN=${IS_NEXTN:-${NEXTN:-0}}

CTX=${CTX:-8192}
PP_N=${PP_N:-2048}; TG_N=${TG_N:-256}
PPNP=${PP_N_PROBE:-1024}; TGNP=${TG_N_PROBE:-128}
THREADS=${THREADS:-$(nproc)}
PROFILE=$(realpath -m "${PROFILE_ABS:-$HERE/tools/prof-$TAG.csv}")
OUT_ENV=$HERE/tools/machine-$TAG.env
OUT=/tmp/bench

# ---------- 1. faits machine ----------
VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
[ -n "$VRAM" ] || fail "no GPU (nvidia-smi) — the port puts the bank on the GPU; without CUDA, use the upstream off config"
RAM=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
RLIM=$(ulimit -l)
if [ "$RLIM" = "unlimited" ]; then PIN=1990; else PIN=$(( RLIM / 1024 - 16 )); [ "$PIN" -gt 1990 ] && PIN=1990; [ "$PIN" -lt 0 ] && PIN=0; fi
MODEL_MIB=$(( $(stat -c %s "$MODEL") / 1048576 ))
[ "$MODEL_MIB" -gt $(( RAM - 2048 )) ] && echo "WARNING: model ${MODEL_MIB} MiB ≈ free RAM ${RAM} MiB — disk cliff risk (see Qwen Q3_K_M tg 6.7). Take a lower quant."

echo "== machine: VRAM=${VRAM} MiB  free RAM=${RAM} MiB  pin=${PIN} MiB  threads=${THREADS}  nextn=${HAS_NEXTN} =="

# ---------- helpers ----------
run_bench() {  # $1=bank (0 = mode off) $2=PPN $3=TGN [$4=CTX override] → $OUT rempli ; rc = 0 ok, sinon échec serveur
    local CTXO=${4:-$CTX}
    rm -f "$OUT/tg.json" "$OUT/pp.json"   # éviter un vieux tg.json qui ferait passer un OOM pour OK
    if [ "$1" = 0 ]; then
        CTX=$CTXO PP_N=$2 TG_N=$3 THREADS=$THREADS MODEL=$MODEL VERB=${VERB:-1} \
            "$HERE/tools/bench.sh" off >/dev/null 2>&1 && return 0 || return 1
    else
        CTX=$CTXO PP_N=$2 TG_N=$3 THREADS=$THREADS MODEL=$MODEL PROFILE=$PROFILE CACHE_MIB=$1 VERB=${VERB:-1} \
            "$HERE/tools/bench.sh" static >/dev/null 2>&1 && return 0 || return 1
    fi
}
measure() {  # parse $OUT → "PP TG HIT" sur stdout (HIT = -1 si absent)
    python3 - "$OUT" <<'PY'
import json, sys, os
o = sys.argv[1]
def num(f):
    t = json.load(open(os.path.join(o, f + '.json')))['timings']
    if not t.get('predicted_ms') or not t.get('prompt_ms'): return 0.0, 0.0
    return (t['prompt_n']/t['prompt_ms']*1000, t['predicted_n']/t['predicted_ms']*1000)
pp, _ = num('pp'); _, tg = num('tg')
u = r = 0
try:
    for line in open(os.path.join(o, 'stats.csv')):
        if line.startswith('layer'): continue
        p = line.split(','); u += int(p[2]); r += int(p[2])*int(p[3])
except FileNotFoundError: pass
hit = 100.0*r/u if u else -1.0
print("%.1f %.2f %.1f" % (pp, tg, hit))
PY
}
is_oom() { grep -qiE "out of memory|resource allocation failed" "$OUT/server.log" 2>/dev/null; }
probe_ok() {  # $1=bank $2=ctx → 0 si le serveur démarre sans OOM (sonde courte pp/tg)
    run_bench "$1" "$PPNP" "$TGNP" "$2" && ! is_oom
}
ceiling_at() {  # $1=ctx $2=seed → écho du plafond en MiB (0 si rien ≥ 1024 ne tient) ; LAST_FAIL = premier OOM vu
    local C=$1 SEED=$2 lo hi mid step OK=0 FAIL=0
    LAST_FAIL=0
    if probe_ok "$SEED" "$C"; then
        OK=$SEED; step=512
        while :; do
            [ $(( OK + step )) -le "$CAP" ] || { FAIL=$(( OK + step )); LAST_FAIL=$FAIL; break; }
            if probe_ok "$(( OK + step ))" "$C"; then OK=$(( OK + step )); step=$(( step * 2 ))
            else FAIL=$(( OK + step )); LAST_FAIL=$FAIL; break; fi
        done
    else
        # seed en OOM : recherche binaire vers le bas (le KV croît linéairement, le seed est proche)
        [ "$SEED" -gt 1024 ] || { LAST_FAIL=$SEED; echo 0; return; }
        lo=1024; hi=$SEED
        probe_ok "$lo" "$C" || { LAST_FAIL=$lo; echo 0; return; }
        OK=$lo
        while [ $(( hi - lo )) -gt 256 ]; do
            mid=$(( (lo + hi) / 2 ))
            if probe_ok "$mid" "$C"; then lo=$mid; OK=$mid; else hi=$mid; LAST_FAIL=$mid; fi
        done
    fi
    if [ "$FAIL" != 0 ] && [ $(( FAIL - OK )) -gt 256 ]; then
        while [ $(( FAIL - OK )) -gt 256 ]; do
            mid=$(( (OK + FAIL) / 2 ))
            if probe_ok "$mid" "$C"; then OK=$mid; else FAIL=$mid; LAST_FAIL=$FAIL; fi
        done
    fi
    echo "$OK"
}

# ---------- 2. baseline off ----------
echo "== baseline off =="
run_bench 0 "$PP_N" "$TG_N" || fail "off bench (baseline) impossible — see $OUT/server.log"
read -r OFF_PP OFF_TG _ <<<"$(measure)"
echo "  off : pp=$OFF_PP tg=$OFF_TG"

# ---------- 3. profil de routage ----------
if [ "$HAS_MOE" -ge 1 ] && [ "${SKIP_PROFILE:-0}" != 1 ]; then
    echo "== routing profile (off config) -> $PROFILE =="
    CTX=$CTX PP_N=$PP_N TG_N=$TG_N THREADS=$THREADS MODEL=$MODEL "$HERE/tools/profile.sh" "$PROFILE" >/dev/null || fail "profile.sh failed"
fi
if [ "$HAS_MOE" -ge 1 ] && [ "$MOE_GEN" != up ]; then [ -f "$PROFILE" ] || fail "profile $PROFILE missing"; fi

# ---------- 4. plafond de bank (VRAM) ----------
CAP=$(( VRAM - 640 ))   # réserve non-experts + KV + compute
CEIL=1024; FAIL=$(( CAP < 1024 ? 1024 : CAP + 1 ))
if [ "$HAS_MOE" -ge 1 ] && [ "${VERIFY_CEILING:-1}" = 1 ]; then
    echo "== bank ceiling search (probe: pp=$PPNP tg=$TGNP) =="
    for b in 2048 4096 6144 8192 12288 16384 32768; do
        [ "$b" -le "$CAP" ] || { FAIL=$b; break; }
        run_bench "$b" "$PPNP" "$TGNP"
        if [ $? -ne 0 ] || is_oom; then FAIL=$b; echo "  probe $b: OOM"; break; fi
        CEIL=$b; echo "  probe $b: OK"
    done
    if [ $(( FAIL - CEIL )) -gt 256 ]; then
        while [ $(( FAIL - CEIL )) -gt 256 ]; do
            mid=$(( (CEIL + FAIL) / 2 ))
            run_bench "$mid" "$PPNP" "$TGNP"
            if [ $? -ne 0 ] || is_oom; then FAIL=$mid; else CEIL=$mid; fi
            echo "  probe $mid: $([ -e $OUT/tg.json ] && echo OK || echo OOM)"
        done
    fi
fi
if [ "$HAS_MOE" -ge 1 ]; then
    echo "  measured ceiling: bank ${CEIL} MiB fits, ${FAIL} MiB OOM (CTX=$CTX)"
else
    echo "  dense model: no bank to size (no MoE cache)"
fi

# ---------- 5. mesure par paliers -> meilleur bank ----------
echo "== tg/pp/hit by steps (pp=$PP_N tg=$TG_N) =="
if [ "$HAS_MOE" -ge 1 ]; then
POINTS=$(python3 - <<PY
seen = set()
for b in (1024, 2048, 4096, $CEIL - 1024, $CEIL - 512, $CEIL):
    if b >= 1024 and b <= $CEIL and b not in seen:
        seen.add(b); print(b)
PY
)
else POINTS=""; fi
BEST_TG=-1; BEST_BANK=0; BEST_PP=0; BEST_HIT=0; ROWS=""; LAST_BANK_OK=0
for b in $POINTS; do
    run_bench "$b" "$PP_N" "$TG_N" || { echo "  bank $b: failed (ignored)"; continue; }
    read -r pp tg hit <<<"$(measure)"
    ROWS="$ROWS  bank $b : tg=$tg pp=$pp hit=$hit\n"
    LAST_BANK_OK=$b
    awk -v a="$tg" -v b="$BEST_TG" 'BEGIN{exit !(a>b)}' && { BEST_TG=$tg; BEST_PP=$pp; BEST_HIT=$hit; BEST_BANK=$b; }
done
printf '%b' "$ROWS"
if [ "$HAS_MOE" -lt 1 ]; then BEST_TG=$OFF_TG; BEST_PP=$OFF_PP; fi
# KV réel : colonne context de la breakdown VRAM du dernier run (log -v ; ligne
# "CUDA0 ... ( self = model + context + compute )"). En mode cache le bank est alloué dans le
# buft « context » : on retranche le bank du dernier run réussi pour isoler le KV.
CTXKV=$(grep -oE '\( *[0-9]+ = *[0-9]+ +\+ *[0-9]+ +\+ *[0-9]+\)' "$OUT/server.log" 2>/dev/null | tail -1 | grep -oE '[0-9]+' | awk 'NR==3')
KV8=0
if [ -n "$CTXKV" ]; then
    KVBYTES=$(( CTXKV - LAST_BANK_OK ))
    [ "$KVBYTES" -ge 0 ] || KVBYTES=$CTXKV   # breakdown sans bank (mode off) : context = KV
    KV8=$(( KVBYTES * 8192 / CTX ))
fi

# ---------- 5b. calibration par ctx (CTX_LIST) ----------
# Le KV croît linéairement avec ctx : plafond prédit au ctx C = CEIL − (C − CTX)·KV8/8192.
# La recherche locale autour de la prediction le VERIFIE et l'affine (mesure réelle, pas
# extrapolation), puis les paliers tg/pp/hit donnent le bank optimal de chaque ctx.
CTX_LIST=${CTX_LIST:-"8192 32768 65536 131072"}
PERCTX=""; SUM_CTX=""
for C in $CTX_LIST; do
    K=$(( C / 1024 ))K
    if [ "$C" -eq "$CTX" ]; then
        # le ctx principal a déjà été mesuré par le flux ci-dessus : alias _<K>K sur les mêmes valeurs
        [ "$HAS_MOE" -ge 1 ] && PERCTX+="BANK_MAX_${K}=\${BANK_MAX_${K}:-$CEIL}\nBANK_BEST_${K}=\${BANK_BEST_${K}:-$BEST_BANK}\nBEST_TG_${K}=\${BEST_TG_${K}:-$BEST_TG}\n"
        continue
    fi
    if [ "$HAS_MOE" -lt 1 ]; then continue; fi
    if [ "${VERIFY_CEILING:-1}" != 1 ] || [ "$CEIL" -le 1024 ]; then
        echo "note: ctx $C ignoré — pas de plafond mesuré à CTX_REF (VERIFY_CEILING=1 requis)"; continue
    fi
    PRED=$(( CEIL - (C - CTX) * KV8 / 8192 ))
    if [ "$PRED" -lt 1024 ]; then
        echo "== ctx $C : plafond prédit $PRED MiB < 1024 — ignoré (KV trop lourd) =="; continue
    fi
    echo "== ctx $C : plafond de bank (seed $PRED par pente KV, sonde pp=$PPNP tg=$TGNP) =="
    CEIL_C=$(ceiling_at "$C" "$PRED")
    echo "  ctx $C : plafond mesuré $CEIL_C MiB"
    if [ "$CEIL_C" -ge 1024 ]; then
        POINTS_C=$(python3 - <<PY
seen = set()
for b in (1024, 2048, 4096, $CEIL_C - 1024, $CEIL_C - 512, $CEIL_C):
    if 1024 <= b <= $CEIL_C and b not in seen:
        seen.add(b); print(b)
PY
)
        BEST_TG_C=-1; BEST_BANK_C=0; BEST_HIT_C=0
        for b in $POINTS_C; do
            run_bench "$b" "$PP_N" "$TG_N" "$C" || { echo "  bank $b: failed (ignored)"; continue; }
            read -r pp tg hit <<<"$(measure)"
            echo "  bank $b : tg=$tg pp=$pp hit=$hit"
            awk -v a="$tg" -v b="$BEST_TG_C" 'BEGIN{exit !(a>b)}' && { BEST_TG_C=$tg; BEST_HIT_C=$hit; BEST_BANK_C=$b; }
        done
        PERCTX+="BANK_MAX_${K}=\${BANK_MAX_${K}:-$CEIL_C}\nBANK_BEST_${K}=\${BANK_BEST_${K}:-$BEST_BANK_C}\nBEST_TG_${K}=\${BEST_TG_${K}:-$BEST_TG_C}\n"
        SUM_CTX+="  ctx $C : plafond $CEIL_C, best bank $BEST_BANK_C → tg=$BEST_TG_C hit=$BEST_HIT_C\n"
    else
        PERCTX+="BANK_MAX_${K}=\${BANK_MAX_${K}:-0}\n"
        SUM_CTX+="  ctx $C : plafond $CEIL_C (< 1024, non servable avec cache)\n"
    fi
done

# ---------- 6. machine-TAG.env ----------
cat > "$OUT_ENV" <<EOF
# calibré le $(date -Is) sur $(hostname) — tools/calibrate.sh $TAG (CTX_REF=$CTX, CTX_LIST="$CTX_LIST", sonde static sans MTP)
# Une variable déjà exportée dans l'environnement a la priorité sur la valeur calibrée.
MODEL=\${MODEL:-$MODEL}
PROFILE=\${PROFILE:-$PROFILE}
PIN=\${PIN:-$PIN}
THREADS=\${THREADS:-$THREADS}
BANK_MAX=\${BANK_MAX:-$CEIL}
BANK_BEST=\${BANK_BEST:-$BEST_BANK}
CTX_REF=\${CTX_REF:-$CTX}
KV_MIB_PER_8K=\${KV_MIB_PER_8K:-$KV8}
MODEL_HAS_NEXTN=\${MODEL_HAS_NEXTN:-$HAS_NEXTN}
MODEL_IS_MOE=\${MODEL_IS_MOE:-$HAS_MOE}
OFF_PP=\${OFF_PP:-$OFF_PP}
OFF_TG=\${OFF_TG:-$OFF_TG}
BEST_TG=\${BEST_TG:-$BEST_TG}
BEST_PP=\${BEST_PP:-$BEST_PP}
BEST_HIT=\${BEST_HIT:-$BEST_HIT}
EOF

if [ -n "$PERCTX" ]; then
    { echo "# calibration par ctx (CTX_LIST) — BANK_BEST_<K>K/BANK_MAX_<K>K (K = ctx/1024) sont"
      echo "# utilisés tels quels par serve-generic.sh au ctx correspondant ; sinon extrapolation KV."
      printf '%b' "$PERCTX"; } >> "$OUT_ENV"
fi

echo "== summary =="
echo "off baseline      : pp=$OFF_PP tg=$OFF_TG"
echo "bank ceiling      : $CEIL MiB (CTX=$CTX, KV≈${KV8} MiB/8k tokens)"
echo "best bank         : $BEST_BANK MiB → tg=$BEST_TG pp=$BEST_PP hit=$BEST_HIT"
if [ -n "$SUM_CTX" ]; then
    echo "par ctx calibré  :"
    printf '%b' "$SUM_CTX"
fi
echo "written           : $OUT_ENV"
echo "examples          : MODEL=$MODEL PROFILE=$PROFILE tools/bench.sh static $([ "$HAS_NEXTN" -gt 0 ] && echo mtp)"
echo "                  : tools/serve.sh   (qwen)   or   tools/serve-lfm.sh   (lfm) — they source machine-$TAG.env"
