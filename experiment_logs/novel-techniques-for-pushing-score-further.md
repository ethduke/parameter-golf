# Novel Techniques for Pushing Parameter Golf Score Further

**Research date:** 2026-05-02  
**Current SOTA:** 1.06108 BPB (PR #1855)  
**Method:** Analyzed 30+ merged PRs, traced each technique cluster to its research lineage, then found adjacent unpublished or unapplied techniques.

---

## Part 1 — Technique Clusters from Merged PRs

### Cluster A: Optimizer (Muon / Newton-Schulz)
PRs: #287, #1218, #1285, #1334, #1394, #1787  
Techniques used: Muon with WD, MuonEq-R (arXiv:2603.28254), Polar Express NS coefficients

### Cluster B: Quantization (GPTQ + compression)
PRs: #63, #162, #414, #1019, #1060, #1179, #1285, #1394  
Techniques used: int6 GPTQ, GPTQ-lite, GPTQ embeddings, brotli, lzma, lrzip, per-group serializer

### Cluster C: Architecture depth tricks
PRs: #1204, #1285, #1334, #1394, #1493  
Techniques used: depth recurrence (loop layers 4-5), parallel residuals (GPT-J style layers 7+)

### Cluster D: Attention improvements
PRs: #265, #287, #315, #1060, #1184  
Techniques used: XSA (exclusive self-attention, arXiv:2603.09078), partial RoPE, GQA

### Cluster E: Embedding augmentation
PRs: #65, #162, #180  
Techniques used: SmearGate, BigramHash embedding table, U-Net skip connections

### Cluster F: Quantization-aware training
PRs: #63, #414  
Techniques used: STE int6 QAT, soft-round QAT (temperature annealing)

### Cluster G: Test-time training (TTT)
PRs: #77, #549, #1413, #1493, #1514, #1530, #1610, #1626, #1667, #1736, #1787, #1851, #1855  
Techniques used: LoRA TTT (doc-independent), score-first legal TTT, phased TTT, global SGD on scored prefix, multi-phase global SGD, warm-start LoRA A, TTT_LORA_ALPHA tuning

### Cluster H: Activation functions
PRs: #549  
Techniques used: LeakyReLU² (negative_slope=0.5)

### Cluster I: Low-rank post-quant correction
PRs: #1667, #1736, #1769, #1787, #1851, #1855  
Techniques used: LQER asymmetric rank-4 correction on int4 quantized weights

### Cluster J: Attention gating
PRs: #1667, #1736, #1787  
Techniques used: Sparse attention head-output gate (96 params/layer), QuantGate (int8 per-row)

### Cluster K: Weight averaging
PRs: #162, #180, #287, #315  
Techniques used: EMA (decay=0.997), SWA

### Cluster L: Tokenizer
PRs: #1184 (Scylla, 998 tokens)  
Techniques used: Custom byte-aware tokenizer

---

## Part 2 — Novel Techniques NOT Yet in the Competition

Each entry includes: paper source, core idea, why it fits, lines-of-code estimate, training-inference mismatch indicator.

---

### 1. QERA — Closed-Form Quantization Error Reconstruction

**Paper:** QERA: An Analytical Framework for Quantization Error Reconstruction  
**arXiv:** 2410.06040 (ICLR 2025)

**What it does:**  
After GPTQ int6 quantization, QERA computes a closed-form low-rank correction matrix that minimizes quantization error using second-order activation statistics. Unlike LQER (already in the competition, rank-4 int4 asymmetric), QERA provides an analytical solution rather than a learned correction, and achieves −0.28 perplexity lower than LQER on WikiText2 at 4-bit.

**Why it fits parameter golf:**  
- Zero additional trainable parameters (correction is computed analytically at quant time)
- Correction stored as a pair of int8 matrices (A ∈ R^{d×r}, B ∈ R^{r×d}, r=4–8), ~same storage as current LQER rank-4 factors
- Applied on top of existing GPTQ int6 — no architecture change
- Could recover ~0.005–0.010 BPB from the quant gap (currently ~0.010 gap from pre-quant to post-quant scores)

**Training-inference mismatch:** No — correction applied at quant time, same at eval.

**Implementation estimate:** ~60 lines — compute Hessian-weighted error, SVD, store AB factors, apply at forward pass.

**Delta estimate:** −0.003 to −0.008 BPB vs current LQER rank-4.

---

### 2. GlowQ — Group-Shared Low-Rank Correction (Selective Variant)

**Paper:** GlowQ: Group-Shared Low-Rank Approximation for Quantized LLMs  
**arXiv:** 2603.25385

**What it does:**  
Rather than applying low-rank correction independently per layer (current LQER approach), GlowQ caches a single shared right factor across an entire group of layers (e.g., all Q projections across layers share a right factor B, with per-layer A factors). Its selective variant (GlowQ-S) applies correction only to the layers where it helps most, reducing storage.

**Why it fits parameter golf:**  
- Current LQER adds rank-4 factors to every layer individually (~large storage cost)
- GlowQ-S applies corrections selectively — could identify the 3–5 layers with worst quantization error and correct only those, freeing artifact budget for more int6 quantization headroom
- 9.6% throughput improvement in eval means faster TTT or more TTT phases within the 600s eval budget

**Training-inference mismatch:** No — correction is fixed at quant time.

**Implementation estimate:** ~80 lines — sort layers by reconstruction error, apply rank-r correction to top-k.

**Delta estimate:** Could reduce artifact by ~100–200 KB vs exhaustive LQER, allowing int5→int6 upgrade on more layers.

---

### 3. HESTIA Temperature-Controlled Softmax QAT

**Paper:** HESTIA: Hessian-Guided Temperature-Controlled Softmax Relaxation for QAT  
**arXiv:** 2601.20745

**What it does:**  
Standard STE QAT (already used in the competition, PR #63/414) applies hard rounding from step 1, creating suboptimal gradient flow. HESTIA replaces the step function with `softmax(logits/T)` where T anneals from high→low during training, maintaining gradient flow early while hardening quantization near the end. Sensitivity is guided by per-tensor Hessian trace, so low-curvature tensors quantize early, high-curvature ones quantize late.

**Why it fits parameter golf:**  
- The competition already uses STE int6 QAT — this is a direct improvement to the same code path
- Hessian trace is a lightweight per-tensor scalar computed once (not per-step overhead)
- Targets the warmdown phase when QAT engages — can be enabled at QUANTIZE_STEP=0.85 and annealed to hard by step 1.0
- Shows 4–5% zero-shot accuracy improvement on ternary LLMs; comparable benefit expected for int6

**Training-inference mismatch:** No (training-only change, artifact unchanged).

**Implementation estimate:** ~50 lines — add temperature schedule, replace `round()` with `softmax_round(x, T)`, compute per-tensor H-trace once.

**Delta estimate:** −0.002 to −0.005 BPB (reducing QAT gap from current ~0.010 to ~0.005).

---

### 4. Mousse — Curvature-Aware Muon with Kronecker Preconditioning

**Paper:** Mousse: Rectifying the Geometry of Muon with Curvature-Aware Preconditioning  
**arXiv:** 2603.09697

**What it does:**  
Standard Muon (including MuonEq-R and Polar Express) assumes isotropic update geometry and applies uniform Newton-Schulz orthogonalization. Mousse whitens the momentum matrix in a Kronecker-factored coordinate system (one Kronecker factor per row/column statistics) before polar decomposition, allowing anisotropic trust regions aligned with actual curvature. Achieves ~12% reduction in training steps (to the same loss) versus Muon.

**Why it fits parameter golf:**  
- The competition currently uses Polar Express + MuonEq-R — Mousse is the next step in this research lineage
- 12% fewer steps to same loss = more budget left for GPTQ calibration or EMA averaging
- Could combine with existing Polar Express coefficients (Mousse changes the geometry of what is being orthogonalized, not the NS polynomial)
- Negligible computational overhead (Kronecker statistics are O(m+n) memory, computed once per step)

**Training-inference mismatch:** No — pure training optimizer change.

**Implementation estimate:** ~70 lines — add Kronecker-factored running statistics, apply left/right preconditioning before Newton-Schulz.

**Delta estimate:** −0.003 to −0.008 BPB from more efficient use of training compute.

---

### 5. AuON Hybrid — Linear-Time Orthogonal Optimizer with Emergency Brake

**Paper:** AuON: A Linear-Time Alternative to Orthogonal Momentum Updates  
**arXiv:** 2509.24320

**What it does:**  
AuON achieves orthogonal-style updates in O(mn) time (vs O(mn·min(m,n)) for Newton-Schulz) by using normalized nonlinear scaling instead of matrix orthogonalization. Hybrid-AuON combines AuON's linear efficiency with 1–2 Newton-Schulz steps and **outperforms Muon** on language modeling. Includes an "emergency brake" that prevents attention logit explosion without manually tuning QK-Gain.

**Why it fits parameter golf:**  
- Faster per-step = more steps in 600s budget = better final model
- The emergency brake could replace the manual `QK_GAIN` hyperparameter sweep (currently 5.0–5.25), freeing a tuning slot
- Linear time means cheaper orthogonalization for large weight matrices like the embedding table

**Training-inference mismatch:** No.

**Implementation estimate:** ~90 lines — implement AuON update rule, add emergency brake, hybrid with 1 NS step.

**Delta estimate:** ~5–8% more steps → −0.003 to −0.006 BPB.

---

### 6. BEMA — Bias-Corrected EMA

**Paper:** Bias-Corrected Iterate Averaging Schemes  
**arXiv:** 2508.00180

**What it does:**  
Standard EMA (decay=0.997, currently used throughout the competition) accumulates an exponentially decaying bias from early poor iterates. BEMA adds a simple bias-correction term: `ema_corrected = ema / (1 - decay^t)` (analogous to Adam's moment correction), eliminating the lag in the first ~1500 steps. This allows using higher EMA decay (e.g., 0.9985 vs 0.997) to get smoother weights without the initial bias.

**Why it fits parameter golf:**  
- Drop-in replacement for the existing EMA update loop — literally 2 lines of code changed
- Allows more aggressive EMA decay without harming early training, potentially improving quantization quality (smoother weights compress better)
- Maintains same artifact, no parameter overhead

**Training-inference mismatch:** No.

**Implementation estimate:** ~5 lines — add step counter, divide by `(1 - decay**step)`.

**Delta estimate:** −0.001 to −0.003 BPB from better weight averaging near quant time.

---

### 7. Turbo-Muon Drop-In (Fewer Newton-Schulz Iterations)

**Paper:** Turbo-Muon: Accelerating Orthogonality-Based Optimization with Pre-Conditioning  
**arXiv:** 2512.04632

**What it does:**  
Turbo-Muon adds a cheap preconditioning step before Newton-Schulz that makes the input matrix better conditioned (closer to orthogonal), allowing convergence with 4 NS iterations instead of 5 while maintaining the same approximation quality. Up to 2.8x speedup in the NS step itself; 5–10% end-to-end training speedup. Drop-in replacement.

**Why it fits parameter golf:**  
- The competition uses `MUON_BACKEND_STEPS=5` — Turbo-Muon can reduce this to 4 with same quality
- Saved computation → more gradient steps in 600s → better model
- Compatible with existing Polar Express coefficients (preconditioning happens before NS)

**Training-inference mismatch:** No.

**Implementation estimate:** ~30 lines — one preconditioning step (row/column normalization or spectral normalization) before the NS loop, reduce steps by 1.

**Delta estimate:** ~5% more steps → −0.002 to −0.004 BPB.

---

### 8. Multi-Token Prediction Auxiliary Head (Training-Only)

**Paper:** Better & Faster Large Language Models via Multi-Token Prediction  
**arXiv:** 2404.19737 (Meta, no parameter overhead at inference)

**What it does:**  
Adds n−1 auxiliary output heads (sharing the trunk) that predict tokens at offsets +2, +3, ..., +n during training. These heads use the same embedding matrix, so inference uses only the original next-token head with no extra parameters or storage. Models trained with 4-token prediction solve 17% more coding problems and achieve lower perplexity on the same training compute.

**Why it fits parameter golf:**  
- **Zero parameter overhead at inference** — auxiliary heads are discarded after training
- No artifact size increase (shared embedding, no new weights saved)
- Training-inference mismatch: model is implicitly trained on a richer signal but evaluated normally
- Particularly effective under short training budgets because each forward pass provides 4x the useful gradient signal

**Training-inference mismatch:** YES — heads used only during training.

**Implementation estimate:** ~40 lines — add 3 auxiliary linear heads (reuse embedding weight), compute auxiliary CE losses for positions +2, +3, +4, add as weighted sum to main loss.

**Delta estimate:** −0.003 to −0.010 BPB (stronger signal per training step, especially beneficial at 5000-step budgets).

---

### 9. MoA — Per-Head Heterogeneous Sliding Window Sizes

**Paper:** MoA: Mixture of Attention Spans  
**arXiv:** 2406.14909

**What it does:**  
Instead of uniform sliding window attention (all heads same window), MoA assigns different window lengths to different attention heads via a profile-based search. Some heads get full context (2048), others get local windows (256, 512). No new learned parameters — it is a static configuration. Increases effective context 3.9×, reduces GPU memory 1.2–1.4×.

**Why it fits parameter golf:**  
- The competition currently uses uniform sequence length during TTT eval (seq_len=2048 or sliding with stride=64)
- Per-head window variation could let some heads specialize in short-range n-gram patterns (cheap) while others cover long document structure (expensive), improving BPB
- Zero parameter overhead — purely a configuration change to the attention mask
- Memory savings could enable slightly longer sequences during training, increasing context

**Training-inference mismatch:** Optionally YES — could use larger windows at inference than training (applying YaRN-style scaling to extend the window).

**Implementation estimate:** ~50 lines — change attention mask construction to use per-head window sizes; add profile search (can grid-search offline).

**Delta estimate:** −0.002 to −0.005 BPB from improved context utilization.

---

### 10. PowerAttention — Exponential Receptive Field with Sliding Window Complexity

**Paper:** PowerAttention  
**arXiv:** 2503.03588

**What it does:**  
Instead of each layer attending to a fixed local window W, PowerAttention uses a sparse pattern where layer d attends to tokens at positions {current, current−1, current−2, current−4, ..., current−2^d}. This gives each token a receptive field of 2^d tokens across d layers (exponential growth) while maintaining O(W) cost per layer. 3.0× faster than full attention at 128K context, and 5–40% better than other static sparse attention.

**Why it fits parameter golf:**  
- Zero new parameters — only changes the attention mask pattern
- Current competition uses full attention (seq_len=2048) — PowerAttention could cover 2^11=2048 tokens from just 11 layers with a window of only 1 (degenerate case), or realistically use W=64 and still cover much more context
- Could replace the sliding window eval with a more efficient pattern that better captures document-level structure
- Particularly good fit for the 11-layer model: d=11 layers gives receptive field of 2^11 positions

**Training-inference mismatch:** No — same mask at train and inference.

**Implementation estimate:** ~30 lines — replace standard causal mask with power-of-2 stride sparse mask.

**Delta estimate:** −0.002 to −0.004 BPB from better long-range context at same compute.

---

### 11. Resonance RoPE (No Extra Compute at Inference)

**Paper:** Resonance RoPE  
**arXiv:** 2403.00071 (ACL 2024 Findings)

**What it does:**  
Standard RoPE (and partial RoPE already in the competition) uses frequencies that may not align with token period distributions. Resonance RoPE refines the interpolation of RoPE frequencies specifically for out-of-distribution positions (train-short-test-long scenario). It improves performance "without additional online computational costs" and outperforms YaRN.

**Why it fits parameter golf:**  
- The competition uses partial RoPE on 16 of 64 head dimensions — Resonance RoPE could be applied to those same dimensions
- No new parameters, no storage increase
- Particularly useful for TTT eval where the model scores documents in a different order than training — the position IDs may be larger than training positions

**Training-inference mismatch:** Could apply Resonance RoPE only at eval time (with larger context window than training), exploiting training-inference mismatch.

**Implementation estimate:** ~25 lines — modify `rope_frequencies` computation to use resonance-corrected wavelengths.

**Delta estimate:** −0.001 to −0.003 BPB from better position encoding.

---

### 12. AGGC — Adaptive Group Gradient Clipping Per Functional Type

**Paper:** AGGC: Adaptive Group Gradient Clipping  
**arXiv:** 2601.11864

**What it does:**  
Current competition uses global gradient clipping (`GRAD_CLIP=0.3`). AGGC partitions parameters by functional type (embeddings, attention Q/K/V, MLP up/down, layernorm scales) and applies separate EMA-tracked gradient norm histories per group, dynamically adjusting clip thresholds. Prevents volatile MLP norms from constraining stable embedding gradients.

**Why it fits parameter golf:**  
- The competition already has separate LR groups (MATRIX_LR vs SCALAR_LR) — AGGC extends this to gradient clipping
- Particularly important when running STE QAT which creates artificially large gradients for some parameter groups
- Negligible compute overhead (one EMA per parameter group, ~10 groups)

**Training-inference mismatch:** No — training-only.

**Implementation estimate:** ~40 lines — group parameters by type, track per-group gradient norm EMA, compute per-group clip threshold.

**Delta estimate:** −0.001 to −0.003 BPB from more effective gradient flow.

---

### 13. SL-SAM — Sharpness-Aware Minimization for Flatter Quantization Minima

**Paper:** Sparse Layer Sharpness-Aware Minimization  
**arXiv:** 2602.09395

**What it does:**  
Applies SAM (seek flat loss minima) selectively to only 21% of parameters at each step, using a multi-armed bandit to identify which layers currently have the steepest gradients. Flat minima are known to quantize better (less sensitivity to weight perturbation). Achieves flat-minima benefits at ~half the compute of vanilla SAM.

**Why it fits parameter golf:**  
- Flatter minima → smaller post-quant performance drop → lower BPB at same artifact size
- The competition currently loses ~0.010 BPB from int6 quantization; flatter pre-quant model would reduce this
- Sparse layer version (only 21% of params perturbed) keeps overhead manageable within 600s budget
- Could be applied only in the last 20% of training (warmdown phase), costing only ~120s extra

**Training-inference mismatch:** No — training-only optimization change.

**Implementation estimate:** ~80 lines — implement SAM perturbation step, bandit layer selector, apply only during warmdown.

**Delta estimate:** −0.002 to −0.006 BPB from reduced quant gap.

---

### 14. Samba Hybrid Layer — Mamba SSM + Sliding Window Attention

**Paper:** Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Models  
**arXiv:** 2406.07522

**What it does:**  
Interleaves Mamba SSM layers with sliding window attention layers. Mamba compresses long-range context into a recurrent hidden state (linear complexity), while attention handles precise local recall. The hybrid achieves 3.73× higher throughput than pure-attention transformer and extrapolates from 4K training to 1M context in zero-shot.

**Why it fits parameter golf:**  
- Replacing 2–3 attention layers with Mamba layers reduces parameter count (Mamba SSM has comparable params but no KV projection growth)
- Freed parameters can be reinvested in wider MLP or more depth recurrence
- For TTT eval: Mamba layers could serve as a cheap "memory" across documents without explicit LoRA adaptation
- Implementation: MLX has Mamba-compatible scan ops

**Training-inference mismatch:** Possible — Mamba state could be accumulated across documents at eval time (rolling state), while training uses teacher-forced resets. This would effectively give the model "free" cross-document context at eval.

**Implementation estimate:** ~120 lines — implement Mamba SSM layer, interleave with existing attention layers, handle state reset at doc boundaries.

**Delta estimate:** −0.003 to −0.008 BPB from improved context modeling + freed parameter budget.

---

### 15. Test-Time Training on Nearest Neighbors (k-NN TTT)

**Paper:** Test-Time Training on Nearest Neighbors  
**arXiv:** 2511.16691

**What it does:**  
Before scoring each validation document, retrieve k=20 nearest-neighbor documents from the training corpus using a pretrained embedding (e.g., the model's own hidden states as a fast approximate index), then fine-tune on those neighbors for 1 gradient step. The retrieval index is built during training and stored as part of the artifact (compressed embeddings).

**Why it fits parameter golf:**  
- Orthogonal to existing LoRA TTT — can be combined (retrieve neighbors first, then run phased TTT)
- Training data can be indexed at low precision (int8 embeddings) → small index footprint
- Particularly effective when test documents differ from training distribution (FineWeb has domain diversity)
- "Smaller models approach larger models' performance" — could offset the 16MB size constraint

**Training-inference mismatch:** YES — retrieval and fine-tuning happen only at eval time.

**Implementation estimate:** ~100 lines — build FAISS index of training doc embeddings during training, retrieve+finetune at eval. Main challenge: index must fit in artifact budget.

**Feasibility concern:** FAISS index of 50K training docs at 512-dim int8 = 50K × 512 = ~25MB — too large. Need heavy compression (e.g., PCA to 64-dim + int4) to fit ~1–2MB in artifact. May be impractical within 16MB budget.

**Delta estimate:** −0.005 to −0.015 BPB if feasible.

---

### 16. AllMem — TTT Memory Networks Inside Sliding Window Layers

**Paper:** AllMem: Combining Sliding Window Attention with Test-Time Training Memory  
**arXiv:** 2602.13680

**What it does:**  
Replaces some attention layers with hybrid "memory-augmented" layers: local sliding window attention for recent tokens + a small neural memory (TTT-style MLP) that is updated in a single SGD step as tokens arrive. At eval, the memory accumulates information across the full document, giving the model a cheap "infinite context" mechanism via the learned memory state.

**Why it fits parameter golf:**  
- The memory module is small (e.g., 2-layer MLP with hidden=64, ~8K params) and quantizable
- For document-level TTT: instead of LoRA adaptation per document, the memory could be updated sequentially as the document is scored (similar to current TTT but using a built-in fast-weight mechanism)
- "Near-lossless performance on 37K context with 4K window" — could allow much longer effective context during TTT eval
- Trained as part of the base model, so no additional eval-time optimization needed

**Training-inference mismatch:** YES — memory state is initialized to zero at train time (teacher forcing) but is accumulated online at eval time.

**Implementation estimate:** ~100 lines — add memory MLP to attention layers, add online gradient update during forward pass at eval.

**Delta estimate:** −0.003 to −0.008 BPB from richer document-level context.

---

### 17. PolyCom Activation — Optimal Approximation Rate Polynomial Composition

**Paper:** Polynomial Composition Activations: Unleashing the Dynamics of Large Language Models  
**arXiv:** 2411.03884 (ICLR 2025)

**What it does:**  
PolyCom replaces standard activations (ReLU², LeakyReLU²) with a polynomial composition that achieves the optimal Sobolev approximation rate. The key variant is `PolyCom-s: x * sigmoid(beta * x^2)` — a learnable-sharpness self-gated activation where beta is a scalar parameter per MLP. This subsumes both SiLU (beta→0) and squared activations (beta large) and finds the optimal interpolation during training.

**Why it fits parameter golf:**  
- Current competition uses `LeakyReLU(0.5)²` (PR #549) — PolyCom-s is a strict generalization
- One scalar beta per MLP layer = 11 extra parameters (negligible)
- Achieves optimal approximation rate → better function approximation per parameter → lower BPB
- Drop-in replacement for the activation function

**Training-inference mismatch:** No.

**Implementation estimate:** ~10 lines — replace `F.leaky_relu(x, 0.5).square()` with `x * torch.sigmoid(beta * x.square())` where `beta` is a learnable scalar.

**Delta estimate:** −0.002 to −0.005 BPB vs LeakyReLU².

---

### 18. Soft-Round QAT with Per-Layer Temperature Scheduling

**Paper:** Training with Quantization Noise  
**arXiv:** 2004.07320 (Facebook Research)

**What it does:**  
Rather than HESTIA's Hessian-guided temperature, this approach randomly quantizes a different subset of weights each forward pass. Unquantized weights receive unbiased gradient; quantized weights get zero gradient (effectively dropping the STE approximation error). Result: unbiased gradients through the non-quantized path, naturally converging to weights that are robust to quantization.

**Why it fits parameter golf:**  
- Simpler than HESTIA but complementary — could be combined
- Applies during warmdown when QAT is enabled (last 15% of training)
- Particularly useful for int5/int6 mixed-precision: can quantize MLP layers to int5 stochastically and let the model learn to compensate
- The competition already uses STE — switching to Quant-Noise is a drop-in

**Training-inference mismatch:** YES (train: stochastic subset quantization; inference: all weights quantized deterministically).

**Implementation estimate:** ~25 lines — randomly select 50% of weight tensors per step to quantize (vs none currently, or STE for all).

**Delta estimate:** −0.002 to −0.004 BPB from reduced QAT gap.

---

### 19. MIN_LR Warmdown Floor Generalization — Cyclic Cooldown

**Paper:** No specific paper — inspired by Trapezoidal/Cyclic LR schedules in the literature  
**Competition lineage:** PR #1787 introduced MIN_LR=0.10 (floor LR at 10% of max)

**What it does:**  
After MIN_LR=0.10 was validated in PR #1787, the next step is a cyclic warmdown: instead of a single monotonic cooldown, run 2–3 short warm-up/cooldown cycles at the end of training. Each cycle: LR rises briefly to 50% of max then decays to MIN_LR. This is similar to Cyclical LR but applied only in the final 20% of training, allowing the model to escape local minima encountered during initial cooldown.

**Why it fits parameter golf:**  
- No new parameters
- Only changes the LR schedule function — 5 lines of code
- Mini-cycles during warmdown have been shown to improve EMA quality (smoother ensemble of minima)
- Fully orthogonal to all other techniques

**Training-inference mismatch:** No.

**Implementation estimate:** ~20 lines — modify LR scheduler to add 2 mini-cycles in last 20% of training.

**Delta estimate:** −0.001 to −0.003 BPB.

---

### 20. Per-Layer Adaptive Clipping (Hessian Trace Variant)

**Paper:** GPTQ-lite in PR #414 already does per-layer clip percentile search.  
**Extension:** Use Hessian trace to weight the per-layer clip threshold — HESTIA's Hessian signal applied to GPTQ clipping instead of QAT.

**What it does:**  
Current GPTQ-lite tries 5 fixed clip percentiles (0.999, 0.9995, 0.9999, 0.99999, 1.0) and picks min-MSE. Hessian-weighted clipping instead computes the Hessian diagonal for each weight matrix (fast to estimate with Hutchinson's estimator, ~100 samples), then chooses a clip threshold that minimizes expected output perturbation (H-weighted MSE) rather than raw weight MSE. High-curvature weights get tighter clipping.

**Why it fits parameter golf:**  
- Better GPTQ quality → smaller quant gap → lower BPB at same artifact
- Hessian estimation: ~200ms overhead on 8×H100, negligible vs 600s budget
- Hutchinson estimator: 50 random vectors, ~50 extra forward passes

**Implementation estimate:** ~50 lines — Hutchinson trace estimator, modify clip search to use H-weighted MSE.

**Delta estimate:** −0.002 to −0.005 BPB from improved quantization quality.

---

## Part 3 — Priority Ranking

Sorted by expected impact × implementation feasibility:

| Rank | Technique | Expected BPB Gain | LOC | Mismatch | Risk |
|------|-----------|-------------------|-----|----------|------|
| 1 | **Multi-Token Prediction Auxiliary Head** (#8) | −0.003 to −0.010 | 40 | YES | Low |
| 2 | **PolyCom-s Activation** (#17) | −0.002 to −0.005 | 10 | No | Very Low |
| 3 | **Mousse Curvature-Aware Muon** (#4) | −0.003 to −0.008 | 70 | No | Medium |
| 4 | **QERA Closed-Form Low-Rank Correction** (#1) | −0.003 to −0.008 | 60 | No | Low |
| 5 | **HESTIA Temperature-Controlled QAT** (#3) | −0.002 to −0.005 | 50 | No | Low |
| 6 | **BEMA Bias-Corrected EMA** (#6) | −0.001 to −0.003 | 5 | No | Very Low |
| 7 | **AllMem Fast-Weight Memory for TTT** (#16) | −0.003 to −0.008 | 100 | YES | High |
| 8 | **Samba Hybrid (Mamba + Attn)** (#14) | −0.003 to −0.008 | 120 | YES | High |
| 9 | **SL-SAM for Flat Minima** (#13) | −0.002 to −0.006 | 80 | No | Medium |
| 10 | **MoA Per-Head Window Sizes** (#9) | −0.002 to −0.005 | 50 | Opt. | Low |
| 11 | **Hessian-Weighted GPTQ Clipping** (#20) | −0.002 to −0.005 | 50 | No | Low |
| 12 | **AuON Hybrid Optimizer** (#5) | −0.003 to −0.006 | 90 | No | Medium |
| 13 | **Turbo-Muon (1 fewer NS step)** (#7) | −0.002 to −0.004 | 30 | No | Very Low |
| 14 | **PowerAttention Sparse Mask** (#10) | −0.002 to −0.004 | 30 | No | Low |
| 15 | **AGGC Per-Group Gradient Clipping** (#12) | −0.001 to −0.003 | 40 | No | Very Low |
| 16 | **Resonance RoPE** (#11) | −0.001 to −0.003 | 25 | Opt. | Very Low |
| 17 | **Quant-Noise Stochastic QAT** (#18) | −0.002 to −0.004 | 25 | YES | Low |
| 18 | **Cyclic Cooldown LR** (#19) | −0.001 to −0.003 | 20 | No | Very Low |
| 19 | **GlowQ-S Selective Low-Rank Quant** (#2) | (budget redir.) | 80 | No | Medium |
| 20 | **k-NN TTT** (#15) | −0.005 to −0.015 | 100 | YES | Very High |

---

## Part 4 — Stack Combinations to Try

### Combo A: "Easy Wins First" (~3 days)
1. BEMA (5 LOC, ablate)
2. PolyCom-s activation (10 LOC, ablate)
3. Multi-token prediction head 4x (40 LOC, ablate)
4. Turbo-Muon 4-step NS (30 LOC, ablate)
5. Stack validated wins

Expected: −0.005 to −0.015 BPB from baseline with minimal risk.

### Combo B: "Optimizer Upgrade" (~2 days)
1. Mousse curvature-aware preconditioning (70 LOC)
2. Validate against Polar Express + MuonEq-R baseline
3. Add AGGC per-group gradient clipping (40 LOC)

Expected: −0.004 to −0.010 BPB.

### Combo C: "Quantization Quality" (~2 days)
1. HESTIA temperature-annealed QAT replacing STE
2. QERA analytical post-quant correction
3. Hessian-weighted GPTQ clipping

Expected: −0.005 to −0.015 BPB from reduced quant gap.

### Combo D: "TTT Extensions" (~3 days)
1. AllMem fast-weight memory in 2 attention layers (replaces those layers)
2. Test cross-document state accumulation at TTT eval time
3. Combine with existing phased TTT schedule

Expected: −0.005 to −0.012 BPB on top of current TTT stack.

---

## Part 5 — What NOT to Try

Based on feasibility analysis:

- **k-NN TTT** (#15): FAISS index too large for 16MB artifact budget — needs 25MB+ for useful retrieval.
- **Full Samba replacement**: Mamba requires custom CUDA kernels; MLX port is non-trivial and the score gain is uncertain.
- **Gated DeltaNet as attention replacement**: Novel architecture changes require full re-ablation from scratch; risk/reward unclear given current stack complexity.
- **nGPT (hypersphere normalization)**: Would require full architecture rewrite; existing RMSNorm stack is deeply integrated.

---

*Generated by Claude Sonnet 4.6 via systematic analysis of 30 merged PRs and targeted literature search.*
