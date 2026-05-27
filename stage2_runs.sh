#!/usr/bin/env bash
# Stage 2 — Novel algorithmic wins (newly implemented + skipped from Stage 1)
# Base = E1: LEAKY=0.3 + MIN_LR=0.10

TORCHRUN=/venv/main/bin/torchrun
SCRIPT=/root/train_gpt.py
LOGS=/root/logs
mkdir -p $LOGS

BASE="MAX_WALLCLOCK_SECONDS=600 LEAKY_RELU_SLOPE=0.3 MIN_LR_RATIO=0.10"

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

# Rebaseline on this server (always — server variance is real)
run "s2_e1_rebase"     ""

# Stage 1 skipped: Value Residual (already in script)
run "s2_value_res"     "VALUE_RESIDUAL=1"

# Newly implemented: DiffAttn (ICLR 2025)
run "s2_diff_attn"     "DIFF_ATTN=1"

# Newly implemented: Hyper-Connections (2025)
run "s2_hyper_conn"    "HYPER_CONN=1"

echo "=== STAGE 2 COMPLETE ==="
