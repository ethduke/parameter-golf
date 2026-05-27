#!/usr/bin/env bash
# Phase D ablations — 1×H100, 600s each, chained sequentially
# Metric: training val_bpb for groups 1-3; roundtrip (NO_EMA=1) for group 4
# Launch: bash phase_d_runs.sh 2>&1 | tee /root/phased_all.log

PY=/venv/main/bin/python
SCRIPT=/root/train_gpt.py
LOGS=/root/logs
mkdir -p $LOGS

BASE="TURBO_MUON=1 NO_EMA=1 MAX_WALLCLOCK_SECONDS=600"

run() {
    local name=$1; shift
    local env_vars="$@"
    echo "=== START $name $(date) ==="
    eval "env $BASE $env_vars $PY $SCRIPT" > "$LOGS/${name}.log" 2>&1
    local rc=$?
    echo "=== END $name rc=$rc $(date) ==="
    # print summary line
    grep -E "val_bpb|stopping_early|train_time" "$LOGS/${name}.log" | tail -5
    echo "---"
}

# ── GROUP 1: Training quality (float BPB metric) ──────────────────────────────
run "d01_baseline"       ""
run "d02_leaky03"        "LEAKY_RELU_SLOPE=0.3"
run "d03_leaky05"        "LEAKY_RELU_SLOPE=0.5"
run "d04_min_lr"         "MIN_LR_RATIO=0.10"
run "d05_neftune"        "NEFTUNE_ALPHA=5.0"
run "d06_zloss"          "Z_LOSS_WEIGHT=1e-4"
run "d07_grokfast"       "GROKFAST=1 GROKFAST_ALPHA=2.0 GROKFAST_DECAY=0.98"
run "d08_adagc"          "ADAGC=1 ADAGC_ETA=3.0"
run "d09_prog_window"    "PROG_WINDOW=1"   # NYI — skip if not implemented
run "d10_rope_pp"        "ROPE_PLUS_PLUS=1" # NYI — skip if not implemented

# ── GROUP 2: Architecture (float BPB metric) ──────────────────────────────────
run "d11_xsa_all"        "XSA_LAST_N=11"
run "d12_relu_attn"      "RELU_ATTN=1"
run "d13_diff_attn"      "DIFF_ATTN=1"     # NYI — skip if not implemented
run "d14_value_res"      "VALUE_RESIDUAL=1"
run "d15_sparse_gate"    "SPARSE_ATTN_GATE=1 SPARSE_ATTN_GATE_WINDOW=12"
run "d16_moa"            "MOA=1"

# ── GROUP 3: Training combo ────────────────────────────────────────────────────
run "d17_training_combo" "LEAKY_RELU_SLOPE=0.3 MIN_LR_RATIO=0.10 NEFTUNE_ALPHA=5.0 Z_LOSS_WEIGHT=1e-4 XSA_LAST_N=11 SPARSE_ATTN_GATE=1"

# ── GROUP 4: Quantization (roundtrip metric — NO_EMA already set) ─────────────
run "d18_lqer"           "QUIP_HAD=0"   # baseline for quant comparison
run "d19_quip_had"       "QUIP_HAD=1"
run "d20_qn_res_cyc"     "QN_NOISE=1 RESONANCE_ROPE=1 CYCLIC_LR=1"  # Phase B winner

echo "=== ALL PHASE D COMPLETE ==="
