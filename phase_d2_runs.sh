#!/usr/bin/env bash
# Phase D2 — remaining Phase D ablations on 8×H100
# Metric: training val_bpb (NO_EMA=1), 600s each
# Launch: bash phase_d2_runs.sh 2>&1 | tee /root/phased2_all.log

TORCHRUN=/venv/main/bin/torchrun
SCRIPT=/root/train_gpt.py
LOGS=/root/logs
mkdir -p $LOGS

BASE="NO_EMA=1 MAX_WALLCLOCK_SECONDS=600"

run() {
    local name=$1; shift
    local env_vars="$@"
    echo "=== START $name $(date) ==="
    eval "env $BASE $env_vars $TORCHRUN --nproc-per-node=8 $SCRIPT" > "$LOGS/${name}.log" 2>&1
    local rc=$?
    echo "=== END $name rc=$rc $(date) ==="
    grep -E "val_bpb|stopping_early|final_int6_roundtrip val_bpb" "$LOGS/${name}.log" | tail -8
    echo "---"
}

# ── BASELINE (8×H100 reference) ───────────────────────────────────────────────
run "d00_8x_baseline"    ""

# ── GROUP 1: Training quality ─────────────────────────────────────────────────
run "d05_neftune"        "NEFTUNE_ALPHA=5.0"
run "d06_zloss"          "Z_LOSS_WEIGHT=1e-4"
run "d07_grokfast"       "GROKFAST=1 GROKFAST_ALPHA=2.0 GROKFAST_DECAY=0.98"
run "d08_adagc"          "ADAGC=1 ADAGC_ETA=3.0"

# ── GROUP 2: Architecture ─────────────────────────────────────────────────────
run "d11_xsa_all"        "XSA_LAST_N=11"
run "d12_relu_attn"      "RELU_ATTN=1"
run "d14_value_res"      "VALUE_RESIDUAL=1"
run "d15_sparse_gate"    "SPARSE_ATTN_GATE=1 SPARSE_ATTN_GATE_WINDOW=12"

# ── GROUP 3: Combos ───────────────────────────────────────────────────────────
run "d17_training_combo" "LEAKY_RELU_SLOPE=0.5 MIN_LR_RATIO=0.10 NEFTUNE_ALPHA=5.0 Z_LOSS_WEIGHT=1e-4 XSA_LAST_N=11 SPARSE_ATTN_GATE=1"

# ── GROUP 4: Quantization (roundtrip metric) ──────────────────────────────────
run "d19_quip_had"       "QUIP_HAD=1"
run "d20_qn_res_cyc"     "QN_NOISE=1 RESONANCE_ROPE=1 CYCLIC_LR=1"

echo "=== ALL PHASE D2 COMPLETE ==="
