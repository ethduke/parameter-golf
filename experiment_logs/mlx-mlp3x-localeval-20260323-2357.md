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
