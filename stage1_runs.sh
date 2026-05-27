#!/usr/bin/env bash
# Stage 1 — Free algorithmic wins (techniques already in script, just enable via env)
# Base config: E1 = LEAKY=0.3 + MIN_LR=0.10 (LEAKY=0.3 matches competition; 0.5 vs 0.3 was noise)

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

# C1: MTP (DeepSeek-V3 multi-token prediction) — biggest novel free bet
run "s1_mtp"          "MTP_NUM_HEADS=2 MTP_LOSS_WEIGHT=0.3"

# C10: Value Residual (ResFormer ACL 2025)
run "s1_value_res"    "VALUE_RESIDUAL=1"

# C14: ReLU Attention (softmax-free)
run "s1_relu_attn"    "RELU_ATTN=1"

echo "=== STAGE 1 COMPLETE ==="
