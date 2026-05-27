#!/usr/bin/env bash
# Stage 4 — FlatQuant (simplified): per-column smoothing + Hadamard
# All export-only, training is identical → same baseline applies.

TORCHRUN=/venv/main/bin/torchrun
SCRIPT=/root/train_gpt.py
LOGS=/root/logs
mkdir -p $LOGS

BASE="MAX_WALLCLOCK_SECONDS=600 LEAKY_RELU_SLOPE=0.3 MIN_LR_RATIO=0.10 TORCHINDUCTOR_CACHE_DIR=/root/torch_cache"

run() {
    local name=$1; shift
    local env_vars="$@"
    echo "=== START $name $(date) ==="
    eval "env $BASE $env_vars $TORCHRUN --nproc-per-node=8 $SCRIPT" > "$LOGS/${name}.log" 2>&1
    local rc=$?
    echo "=== END $name rc=$rc $(date) ==="
    grep -E "val_bpb|stopping_early|final_int6_roundtrip|final_int6_sliding_window" "$LOGS/${name}.log" | tail -10
    echo "---"
}

# Re-baseline (script changed)
run "s4_e1_rebase"        ""

# FlatQuant @ alpha=0.5 (default, balanced smoothing)
run "s4_flatquant_a05"    "FLATQUANT=1 FLATQUANT_ALPHA=0.5"

# FlatQuant @ alpha=0.25 (lighter smoothing — close to baseline)
run "s4_flatquant_a025"   "FLATQUANT=1 FLATQUANT_ALPHA=0.25"

# FlatQuant @ alpha=0.75 (heavier smoothing — close to full normalize)
run "s4_flatquant_a075"   "FLATQUANT=1 FLATQUANT_ALPHA=0.75"

echo "=== STAGE 4 COMPLETE ==="
