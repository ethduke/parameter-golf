#!/usr/bin/env bash
# Stage 3 — Novel quant + architecture (newly implemented post-Stage-2)
# Base = E1: LEAKY=0.3 + MIN_LR=0.10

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

# Re-baseline (script was modified — must re-confirm reproducibility)
run "s3_e1_rebase"  ""

# DeepSeek MLA: latent-rank KV compression — saves ~2.2M params
run "s3_mla"        "MLA=1"

# DuQuant: column permutation + Hadamard rotation for quantization
run "s3_duquant"    "DUQUANT=1"

# Combo: MLA + DuQuant (orthogonal — architecture + export)
run "s3_mla_duquant" "MLA=1 DUQUANT=1"

echo "=== STAGE 3 COMPLETE ==="
