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
