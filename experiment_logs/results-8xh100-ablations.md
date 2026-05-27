# 8×H100 ablation results

All runs: 600s wallclock, 8×H100, NO_EMA=1, `MAX_WALLCLOCK_SECONDS=600`, ~5900 steps.
Sliding-window BPB is the competition metric.

Noise floor: 0.001 BPB at 3-seed mean. Differences <0.001 are equivalent.

## Phase D (1×H100, ~580 steps) — short-budget exploration

| Run | Config | Train val_bpb | Roundtrip bpb |
|-----|--------|--------------|---------------|
| d01_baseline | — | 1.5869 | 3.2159 |
| d02_leaky03 | LEAKY=0.3 | 1.5910 | 3.1930 |
| d03_leaky05 | LEAKY=0.5 | 1.5891 | **3.0782** |
| d04_min_lr | MIN_LR_RATIO=0.10 | **1.5195** | 3.1247 |

## Phase D2 (8×H100) — baseline reference

| Run | Config | Train val_bpb | Roundtrip | Sliding-window |
|-----|--------|--------------|-----------|----------------|
| d00_8x_baseline | — | 1.1463 | 1.1558 | 1.1322 |

## Stage 0 (8×H100) — confirm short-budget findings at full budget

| Run | Config | Train val_bpb | Roundtrip | Sliding-window | Verdict |
|-----|--------|--------------|-----------|----------------|---------|
| s0_e1_rebase | LEAKY=0.5 + MIN_LR=0.10 | 1.1484 | 1.1517 | **1.1282** | reference (E1 stack) |
| s0_a1_phaseb_combo | + QN_NOISE + RESONANCE_ROPE + CYCLIC_LR | 1.3861 | 1.3651 | **1.3424** | ❌ +0.214 CATASTROPHIC |
| s0_a2_leaky03_8x | LEAKY=0.3 + MIN_LR=0.10 | 1.1496 | 1.1515 | **1.1279** | tied with 0.5 (Δ=0.0003) |

## Stage 1 (8×H100) — partial

| Run | Config | Train val_bpb | Roundtrip | Sliding-window | Verdict |
|-----|--------|--------------|-----------|----------------|---------|
| s1_mtp | LEAKY=0.3 + MIN_LR=0.10 + MTP_NUM_HEADS=2 MTP_LOSS_WEIGHT=0.3 | 1.1632 | 1.1673 | **1.1433** | ❌ +0.015 |

## Stage 2 (8×H100) — DiffAttn / Hyper-Connections / Value Residual

Base: LEAKY=0.3 + MIN_LR=0.10

| Run | Config | Train val_bpb | Roundtrip | Sliding-window | Verdict |
|-----|--------|--------------|-----------|----------------|---------|
| s2_e1_rebase | — (baseline) | 1.1486 | 1.1505 | **1.1270** | reference |
| s2_value_res | VALUE_RESIDUAL=1 | 1.1709 | 1.1715 | 1.5798 | ❌ +0.45 (eval-path bug + bad training) |
| s2_diff_attn | DIFF_ATTN=1 (ICLR 2025) | 1.1986 | 1.2130 | 1.1898 | ❌ +0.063 (217ms/step → halved training) |
| s2_hyper_conn | HYPER_CONN=1 (2025) | 1.1550 | 1.1578 | 1.1344 | ❌ +0.007 marginal |

## Stage 3 (8×H100) — MLA + DuQuant + combo

| Run | Config | Train val_bpb | Roundtrip | Sliding-window | Verdict |
|-----|--------|--------------|-----------|----------------|---------|
| s3_e1_rebase | — (baseline) | 1.1485 | 1.1505 | **1.1269** | reference |
| s3_mla | MLA=1 MLA_LATENT_DIM=64 | 1.1736 | 1.1747 | 1.1512 | ❌ +0.024 (DeepSeek MLA — frees 2.2M params, loses K/V expressivity) |
| s3_duquant | DUQUANT=1 | 1.1485 | 1.1508 | 1.1272 | ≈ tied (+0.0003) |
| s3_mla_duquant | MLA=1 DUQUANT=1 | 1.1725 | 1.1735 | 1.1501 | ❌ +0.023 |

## Stage 4 (8×H100) — FlatQuant α sweep ✅ FIRST WIN

Simplified FlatQuant (NeurIPS 2024): per-column smoothing `σ_j = max(|W[:,j]|)^α` + Hadamard + int6 per-row.
Storage: one fp16 σ per column (~22KB total overhead).

| Run | Config | Train val_bpb | Roundtrip | Sliding-window | Verdict |
|-----|--------|--------------|-----------|----------------|---------|
| s4_e1_rebase | — (baseline) | 1.1497 | 1.1518 | **1.1283** | reference |
| **s4_flatquant_a05** | **FLATQUANT=1 ALPHA=0.5** | **1.1486** | **1.1492** | **1.1255** | **✅ −0.0028 (first win, above 0.001 noise floor)** |
| s4_flatquant_a025 | FLATQUANT=1 ALPHA=0.25 | (interrupted — SSH down) | — | — | — |
| s4_flatquant_a075 | FLATQUANT=1 ALPHA=0.75 | queued | — | — | — |

# Findings

1. **FlatQuant (α=0.5) is the first novel win**: sliding-window −0.0028 BPB. Per-column sqrt smoothing before Hadamard rotation improves quantization precision in high-activation columns.
2. **Pure architectural novelty consistently regresses** at this scale: DiffAttn, Hyper-Connections, Value Residual, MTP, MLA all hurt BPB. Competition base is too optimized for additive architecture changes.
3. **Export-only techniques (DuQuant, FlatQuant) are the right axis**: don't slow training, don't eat param budget, can compound.
4. **MIN_LR_RATIO=0.10** confirmed −0.005 BPB on top of competition defaults at full budget.
5. **Short-budget regularization wins do not transfer**. Phase B combo (QN+RES+CYCLIC) won −0.104 BPB at 580 steps but +0.214 BPB at 5900 steps.
6. **LEAKY=0.5 vs 0.3 is statistically tied at full budget** (Δ=0.0003 ≪ 0.001 noise floor).
7. **MTP (DeepSeek-V3) doesn't transfer to 16MB**. Extra prediction heads compete for tight parameter budget.
8. **Sliding-window eval is 8× faster on 8×H100** than 1×H100 (~95s vs ~840s).
9. **Server-to-server variance: ±0.001 BPB** on E1 re-runs. Re-baseline on every new server.

# Competition reference

- Competition leaderboard SOTA: **1.05651** BPB (PR #2135)
- Open PR #1911 (pre-quant TTT + CaseOps): **1.03540** BPB
- Our current best (E1 + FlatQuant α=0.5): **1.1255** BPB → gap 0.069
