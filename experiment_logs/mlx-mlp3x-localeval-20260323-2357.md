# MLX MLP3x Local Eval Log

- Branch: `mlx/mlp3x-localeval-20260323-2357`
- Parent baseline branch: `mlx/instrumentation-20260323-2119`
- Goal: test whether a simple MLP-heavier architecture (`MLP_MULT=3`) looks directionally promising on a medium local subset before touching the trainer code again
- Status: in progress

## Run 1

- Hypothesis: `MLP_MULT=3` at fixed `9 x 512` should improve local validation enough to justify later size-aware retuning.
- Planned comparison:
  - baseline reference: `localeval_q_base_50`
  - new run: same medium subset and training settings, only `MLP_MULT=3`
- Result:
  - baseline reference (`9 x 512`, `MLP_MULT=2`):
    - params `17,059,912`
    - artifact `8,652,519`
    - float `val_bpb` `2.548004`
    - roundtrip `val_bpb` `2.549587`
    - roundtrip delta `+0.001584`
    - step time about `0.94s`
  - new run (`9 x 512`, `MLP_MULT=3`):
    - params `21,778,504`
    - artifact `10,330,957`
    - float `val_bpb` `2.560458`
    - roundtrip `val_bpb` `2.562884`
    - roundtrip delta `+0.002426`
    - step time about `1.07s`
- Read:
  - at fixed depth and width, `MLP_MULT=3` is clearly worse on this local protocol.
  - it increases params and artifact bytes materially while also degrading both float and roundtrip validation.
- the simple “just widen the MLP” direction is not promising in this harness without some compensating architecture change.
- Decision: REJECT

## Run 2

- Hypothesis: the `MLP_MULT=3` direction may still work if some depth is traded away; test `NUM_LAYERS=8`, `MLP_MULT=3`.
- Result:
  - baseline reference (`9 x 512`, `MLP_MULT=2`):
    - params `17,059,912`
    - artifact `8,652,519`
    - float `val_bpb` `2.548004`
    - roundtrip `val_bpb` `2.549587`
    - roundtrip delta `+0.001584`
    - step time about `0.94s`
  - new run (`8 x 512`, `MLP_MULT=3`):
    - params `19,417,152`
    - artifact `9,780,000`
    - float `val_bpb` `2.518481`
    - roundtrip `val_bpb` `2.519009`
    - roundtrip delta `+0.000528`
    - step time about `0.86s`
- Read:
  - this is materially better than the baseline on both float and roundtrip validation under the same 50-step local protocol.
  - it is also faster per step than the baseline despite having more parameters, which makes it a stronger local candidate than `9L x MLP3`.
  - the artifact is larger by about `1.13 MB`, but still comfortably below the 16 MB challenge limit in this local export path.
- Decision: KEEP

## Current Take

- `9L x MLP3` is a clean reject.
- `8L x MLP3` is the first MLP-heavier variant that looks genuinely promising in this MLX harness.
- Next useful follow-up: test whether `8L x MLP3` still looks best once export policy is fixed and whether a nearby point such as `8L x MLP2.5-2.75` or `7L x MLP3` is an even better size/quality tradeoff.

## Patch 1

- Change: add `MLP_HIDDEN_DIM` so local ablations can probe non-integer MLP widths without touching model code again.
- Reason: the promising region now sits between baseline `2x` and `3x` MLP width, and integer-only jumps are too coarse.
- Decision: KEEP

## Run 3

- Hypothesis: `8L` with explicit `MLP_HIDDEN_DIM=1280` (2.5x) might preserve most of the `8L x MLP3` quality gain while giving back some bytes.
- Result:
  - `8L x MLP3` reference:
    - params `19,417,152`
    - artifact `9,780,000`
    - float `val_bpb` `2.518481`
    - roundtrip `val_bpb` `2.519009`
    - roundtrip delta `+0.000528`
    - step time about `0.86s`
  - new run (`8L`, `MLP_HIDDEN_DIM=1280`):
    - params `17,320,000`
    - artifact `8,674,206`
    - float `val_bpb` `2.540489`
    - roundtrip `val_bpb` `2.541212`
    - roundtrip delta `+0.000722`
    - step time about `0.95s`
- Read:
  - the midpoint variant improves over the original `9L x MLP2` baseline, but it does not beat `8L x MLP3`.
  - `8L x MLP3` remains clearly stronger on both float and roundtrip validation, and is even faster in this local protocol.
  - the `1280` hidden size does buy back about `1.1 MB` of artifact size, so it is a viable size-aware fallback, not the lead candidate.
- Decision: KEEP as secondary point, not primary

## Updated Take

- Primary local candidate on this branch: `8L x 512`, `MLP_MULT=3`.
- Secondary size-aware fallback: `8L x 512`, `MLP_HIDDEN_DIM=1280`.
- Next useful follow-up: test `7L x MLP3` or an `8L` hidden size between `1280` and `1536` if we want to keep trading bytes against quality.
