#!/usr/bin/env bash
# Stage 0 — Confirm our novel findings at 8×H100 full budget
# All runs build on E1 base (LEAKY=0.5 + MIN_LR=0.10)

TORCHRUN=/venv/main/bin/torchrun
SCRIPT=/root/train_gpt.py
LOGS=/root/logs
mkdir -p $LOGS

run() {
    local name=$1; shift
    local env_vars="$@"
    echo "=== START $name $(date) ==="
    eval "env MAX_WALLCLOCK_SECONDS=600 $env_vars $TORCHRUN --nproc-per-node=8 $SCRIPT" > "$LOGS/${name}.log" 2>&1
    local rc=$?
    echo "=== END $name rc=$rc $(date) ==="
    grep -E "val_bpb|stopping_early|final_int6_roundtrip|final_int6_sliding_window" "$LOGS/${name}.log" | tail -10
    echo "---"
}

# Re-baseline on this server (~$5)
run "s0_e1_rebase"        "LEAKY_RELU_SLOPE=0.5 MIN_LR_RATIO=0.10"

# A1: Confirm Phase B combo at 8×H100 (~$5)
run "s0_a1_phaseb_combo"  "LEAKY_RELU_SLOPE=0.5 MIN_LR_RATIO=0.10 QN_NOISE=1 RESONANCE_ROPE=1 CYCLIC_LR=1"

# A2: Re-test LEAKY=0.3 at 8×H100 (~$5) — does competition's choice actually win at full budget?
run "s0_a2_leaky03_8x"    "LEAKY_RELU_SLOPE=0.3 MIN_LR_RATIO=0.10"

echo "=== STAGE 0 COMPLETE ==="
