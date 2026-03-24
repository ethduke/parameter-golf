# MLX Instrumentation Experiment Log

- Branch: `mlx/instrumentation-20260323-2119`
- Goal: add missing instrumentation to the MLX baseline without changing model behavior
- Status: in progress

## Patch 1

- Hypothesis: per-group parameter accounting plus an explicit artifact byte estimate will make local runs easier to compare and debug before any modeling changes.
- Planned smoke test: run a tiny MLX training job, verify new log lines and summary JSON are produced, and confirm the trainer still completes final quantized roundtrip evaluation.
- Smoke test command: `RUN_ID=smoke_instr_subset DATA_PATH=./data/datasets/fineweb10B_sp1024_smoke TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model VOCAB_SIZE=1024 ITERATIONS=1 WARMUP_STEPS=1 TRAIN_BATCH_TOKENS=8192 GRAD_ACCUM_STEPS=1 TRAIN_SEQ_LEN=256 VAL_BATCH_SIZE=65536 TRAIN_LOG_EVERY=1 PARAM_GROUP_LOG_LIMIT=8 python3 train_gpt_mlx.py`
- Smoke test result:
  - trainer completed warmup, 1 train step, validation, model save, int8/zlib export, roundtrip eval
  - new startup instrumentation emitted `code_bytes`, `model_param_bytes`, and `param_group:*` lines
  - new summary artifact written to `logs/smoke_instr_subset.summary.json`
  - artifact estimate from summary: `5,097,798` bytes total (`53,663` code + `5,044,135` quantized model)
- Decision: KEEP

## Patch 2

- Hypothesis: logging the float-to-quantized validation delta explicitly will make post-quant regressions visible without manual log diffing.
- Planned smoke test: rerun the same tiny subset job and verify a `final_int8_zlib_roundtrip_delta` line plus `float_final` and `roundtrip_delta` fields in the summary JSON.
- Smoke test command: `RUN_ID=smoke_instr_delta DATA_PATH=./data/datasets/fineweb10B_sp1024_smoke TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model VOCAB_SIZE=1024 ITERATIONS=1 WARMUP_STEPS=1 TRAIN_BATCH_TOKENS=8192 GRAD_ACCUM_STEPS=1 TRAIN_SEQ_LEN=256 VAL_BATCH_SIZE=65536 TRAIN_LOG_EVERY=1 PARAM_GROUP_LOG_LIMIT=8 python3 train_gpt_mlx.py`
- Smoke test result:
  - trainer completed end to end and emitted `final_int8_zlib_roundtrip_delta val_loss:+0.235367 val_bpb:+0.139135`
  - summary artifact `logs/smoke_instr_delta.summary.json` now includes `float_final` and `roundtrip_delta`
- updated artifact estimate: `5,098,731` bytes total (`54,552` code + `5,044,179` quantized model)
- Decision: KEEP

## Patch 3

- Hypothesis: before changing export policy, the trainer should expose quantized payload by tensor group and storage mode so we know which tensors actually dominate artifact bytes.
- Smoke test command: `RUN_ID=smoke_quant_breakdown DATA_PATH=./data/datasets/fineweb10B_sp1024_smoke TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model VOCAB_SIZE=1024 ITERATIONS=1 WARMUP_STEPS=1 TRAIN_BATCH_TOKENS=8192 GRAD_ACCUM_STEPS=1 TRAIN_SEQ_LEN=256 VAL_BATCH_SIZE=65536 TRAIN_LOG_EVERY=1 PARAM_GROUP_LOG_LIMIT=8 python3 train_gpt_mlx.py`
- Smoke test result:
  - trainer emitted `quant_mode:*` and `quant_group:*` lines and completed roundtrip eval
  - summary artifact `logs/smoke_quant_breakdown.summary.json` now includes `quantization.group_stats` and `quantization.mode_stats`
  - dominant payload is matrix quantization: `quant_mode:int8 tensors:55 payload_bytes:17096704`
  - top per-group payloads are the MLP matrices, each about `1,051,648` bytes after quantization
- Decision: KEEP

## Patch 4

- Hypothesis: adding explicit export controls for fp16 embeddings and int6-equivalent quantization on a selected block range will give the MLX harness a useful first quantization search surface without changing training behavior.
- Planned smoke test: rerun the tiny subset job with non-default export flags and verify the logs/summary show the active config, changed mode breakdown, and a completed roundtrip eval.
- Smoke test command: `RUN_ID=smoke_quant_controls DATA_PATH=./data/datasets/fineweb10B_sp1024_smoke TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model VOCAB_SIZE=1024 ITERATIONS=1 WARMUP_STEPS=1 TRAIN_BATCH_TOKENS=8192 GRAD_ACCUM_STEPS=1 TRAIN_SEQ_LEN=256 VAL_BATCH_SIZE=65536 TRAIN_LOG_EVERY=1 PARAM_GROUP_LOG_LIMIT=8 QUANT_FP16_EMBED=1 QUANT_INT6_LAYER_START=3 QUANT_INT6_LAYER_END=5 python3 train_gpt_mlx.py`
- Smoke test result:
  - trainer emitted `quant_config:fp16_embed:True int6_layer_start:3 int6_layer_end:5`
  - mode breakdown changed as expected: `int8` tensors `36`, `int6` tensors `18`, `fp16_embed` tensors `1`
  - summary artifact `logs/smoke_quant_controls.summary.json` includes `quantization.config`
- roundtrip eval completed with `val_bpb` delta `+0.121961`
- artifact estimate under this config was `4,711,978` bytes total on the smoke subset
- Decision: KEEP

## Export Sweep 1

- Goal: compare the first export-policy knobs on a fixed tiny real-format subset after 1 train step.
- Shared command shape: `DATA_PATH=./data/datasets/fineweb10B_sp1024_smoke TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model VOCAB_SIZE=1024 ITERATIONS=1 WARMUP_STEPS=1 TRAIN_BATCH_TOKENS=8192 GRAD_ACCUM_STEPS=1 TRAIN_SEQ_LEN=256 VAL_BATCH_SIZE=65536 TRAIN_LOG_EVERY=1 PARAM_GROUP_LOG_LIMIT=8 python3 train_gpt_mlx.py`
- Results:
  - `sweep_q_base`: artifact `5,104,521`, roundtrip `val_bpb` `11.152743`, delta `+0.137362`
  - `sweep_q_fp16embed`: artifact `5,517,230`, roundtrip `val_bpb` `11.135734`, delta `+0.120483`
  - `sweep_q_int6_3_5`: artifact `4,300,280`, roundtrip `val_bpb` `11.151848`, delta `+0.137277`
  - `sweep_q_fp16embed_int6_3_5`: artifact `4,712,102`, roundtrip `val_bpb` `11.136719`, delta `+0.122508`
  - `sweep_q_int6_all`: artifact `2,687,773`, roundtrip `val_bpb` `11.157001`, delta `+0.143632`
- Read:
  - `fp16` embeddings help the roundtrip gap meaningfully, but cost about `+412k` bytes on this smoke setup.
  - mid-layer `int6` saves about `-804k` bytes with almost no extra roundtrip damage versus the baseline export.
  - all-layer `int6` compresses much harder, but degrades the roundtrip gap the most in this sweep.
- Next candidate: try `fp16` embeddings plus a narrower `int6` slice, or restrict `int6` to MLP weights only instead of all matrices in a layer range.

## Patch 5

- Hypothesis: the layer-range `int6` control is too coarse, and an `mlp`-only selector should preserve more roundtrip quality because MLP weights dominate payload.
- Smoke test / ablation commands:
  - `RUN_ID=sweep_q_int6_3_5_mlp ... QUANT_INT6_LAYER_START=3 QUANT_INT6_LAYER_END=5 QUANT_INT6_TARGET=mlp python3 train_gpt_mlx.py`
  - `RUN_ID=sweep_q_fp16embed_int6_3_5_mlp ... QUANT_FP16_EMBED=1 QUANT_INT6_LAYER_START=3 QUANT_INT6_LAYER_END=5 QUANT_INT6_TARGET=mlp python3 train_gpt_mlx.py`
- Result:
  - `int6` on layers `3..5`, all matrices: artifact `4,300,280`, roundtrip `val_bpb` `11.151848`, delta `+0.137277`
  - `int6` on layers `3..5`, `mlp` only: artifact `4,713,264`, roundtrip `val_bpb` `11.149791`, delta `+0.137254`
  - `fp16_embed + int6 3..5`, all matrices: artifact `4,712,102`, roundtrip `val_bpb` `11.136719`, delta `+0.122508`
  - `fp16_embed + int6 3..5`, `mlp` only: artifact `5,126,336`, roundtrip `val_bpb` `11.135319`, delta `+0.120471`
- Read:
  - `mlp`-only `int6` does improve the roundtrip gap a bit.
  - the improvement is small on this smoke setup and costs about `+413k` bytes relative to quantizing all matrices in the same layer range.
- the selector is still worth keeping because it creates a clean quality/size tradeoff instead of forcing one coarse policy.
- Decision: KEEP

## Export Sweep 2

- Goal: narrow the promising region around `fp16_embed=1` by shrinking the `int6` range and comparing `all` vs `mlp`.
- Results:
  - `fp16` only: artifact `5,517,230`, roundtrip `val_bpb` `11.135734`
  - `fp16 + int6 3..5 all`: artifact `4,712,102`, roundtrip `val_bpb` `11.136719`
  - `fp16 + int6 3..4 all`: artifact `4,983,028`, roundtrip `val_bpb` `11.136491`
  - `fp16 + int6 4..5 all`: artifact `4,982,794`, roundtrip `val_bpb` `11.133815`
  - `fp16 + int6 4..4 all`: artifact `5,248,980`, roundtrip `val_bpb` `11.136588`
  - `fp16 + int6 3..4 mlp`: artifact `5,256,329`, roundtrip `val_bpb` `11.135497`
  - `fp16 + int6 4..5 mlp`: artifact `5,255,275`, roundtrip `val_bpb` `11.136167`
  - `fp16 + int6 4..4 mlp`: artifact `5,387,290`, roundtrip `val_bpb` `11.136056`
- Read:
  - the best config in this sweep was `fp16_embed=1`, `int6` on layers `4..5`, target `all`.
  - that beat `fp16`-only on both size and roundtrip quality: about `-534k` bytes and slightly lower roundtrip `val_bpb`.
  - shrinking to a single layer or using `mlp`-only lost most of the benefit.

## Export Probe 1

- Goal: test whether the `4..5 all` win came from just layer `5` or from attention-only quantization.
- Results:
  - `fp16 + int6 5..5 all`: artifact `5,249,905`, roundtrip `val_bpb` `11.135760`
  - `fp16 + int6 5..5 mlp`: artifact `5,387,359`, roundtrip `val_bpb` `11.134498`
  - `fp16 + int6 4..5 attn`: artifact `5,248,562`, roundtrip `val_bpb` `11.133426`
- Read:
  - `4..5 attn` slightly improved roundtrip quality further, but gave back about `+266k` bytes versus `4..5 all`.
- `5..5 all` was not enough to preserve the `4..5 all` tradeoff.
- current best balanced export candidate on the smoke subset is still `fp16_embed=1`, `int6` on layers `4..5`, target `all`.

## Local Eval 1

- Goal: test whether the smoke-subset export winner survives a less toy local run.
- Setup:
  - dataset: `fineweb10B_sp1024_localeval`
  - train tokens: `1,048,576`
  - val tokens: `262,144`
  - training: `50` steps, `TRAIN_BATCH_TOKENS=32768`, `TRAIN_SEQ_LEN=256`
- Seed `1337`:
  - baseline export: artifact `8,652,519`, float `val_bpb` `2.548004`, roundtrip `2.549587`, delta `+0.001584`
  - `fp16_embed + int6 4..5 all`: artifact `7,981,554`, float `val_bpb` `2.552557`, roundtrip `2.555317`, delta `+0.002760`
- Seed `2024`:
  - baseline export: artifact `8,644,086`, float `val_bpb` `2.550268`, roundtrip `2.552775`, delta `+0.002507`
  - `fp16_embed + int6 4..5 all`: artifact `8,040,506`, float `val_bpb` `2.549960`, roundtrip `2.552037`, delta `+0.002077`
- Read:
  - the candidate export consistently saves about `0.60-0.67 MB`.
  - roundtrip quality is mixed across seeds: worse on `1337`, better on `2024`.
  - this is not strong enough evidence to call the candidate a clear win beyond smoke tests.

## Local Eval 2

- Goal: test whether `fp16_embed + int6 4..5 attn` is a better medium-run compromise than `4..5 all`.
- Seed `1337`: artifact `8,142,779`, float `val_bpb` `2.600574`, roundtrip `2.598053`, delta `-0.002521`
- Seed `2024`: artifact `8,401,577`, float `val_bpb` `2.570288`, roundtrip `2.573774`, delta `+0.003486`
- Read:
  - this variant is too unstable on the current local protocol.
  - it does not beat `4..5 all` as a reliable candidate.

## Current Take

- Keep the export controls and the `4..5 all` recipe as a live candidate, but not as a promoted default.
- The strongest conclusion so far is size-only: `fp16_embed + int6 4..5 all` reliably cuts artifact bytes.
- The quality conclusion is unresolved; the next useful step is either:
  - repeat the medium local comparison across more seeds, or
  - hold export fixed and move on to a training-side idea with more upside than export-only tuning.

## Patch 6

- Hypothesis: export comparisons should be done on identical trained weights; otherwise training variance contaminates the quantization conclusion.
- Change: added `LOAD_MODEL_PATH` so the trainer can load a saved MLX `.npz`, run float eval, then export and roundtrip-eval without training.
- Smoke test:
  - `LOAD_MODEL_PATH=./logs/localeval_q_base_50_mlx_model.npz` with baseline export
  - `LOAD_MODEL_PATH=./logs/localeval_q_base_50_mlx_model.npz` with `fp16_embed + int6 4..5 all`
- Result:
  - hook worked as intended and produced same-checkpoint export comparisons
  - seed `1337` checkpoint:
    - baseline export: artifact `8,653,962`, delta `+0.001584`
    - candidate export: artifact `8,027,723`, delta `+0.002041`
  - seed `2024` checkpoint:
    - baseline export: artifact `8,645,529`, delta `+0.002507`
    - candidate export: artifact `8,020,259`, delta `+0.002685`
- Read:
  - `fp16_embed + int6 4..5 all` consistently saves about `0.62 MB` on the medium subset.
  - on the same trained weights, it also consistently worsens the roundtrip gap slightly relative to baseline export.
  - this is strong enough to drop it as the current quality-leading export candidate while keeping it as a size-saving option.
- Decision: KEEP

## Updated Take

- Export-only tuning has reached diminishing returns on this branch.
- Current evidence says:
  - baseline export is still the safer quality choice
  - `fp16_embed + int6 4..5 all` is a size optimization, not a clear quality optimization
- The next higher-upside move should be training-side rather than more export search.
