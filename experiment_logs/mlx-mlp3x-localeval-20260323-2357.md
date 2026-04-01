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

## Run 4

- Hypothesis: `7L x MLP3` may keep most of the `8L x MLP3` quality gain while giving back bytes.
- Result:
  - params `17,055,288`
  - artifact `8,604,839`
  - float `val_bpb` `2.528432`
  - roundtrip `val_bpb` `2.530273`
  - roundtrip delta `+0.001841`
  - step time about `0.84s`
- Read:
  - clearly better than the original baseline on both float and roundtrip metrics.
  - not as strong as `8L x MLP3` on quality, but much closer in artifact size to the baseline.
  - stronger size/quality tradeoff than `8L x hidden=1280`.
- Decision: KEEP

## Run 5

- Hypothesis: `8L` with `MLP_HIDDEN_DIM=1408` may land between the `1280` fallback and the `8L x MLP3` leader.
- Result:
  - params `18,368,576`
  - artifact `9,148,827`
  - float `val_bpb` `2.523083`
  - roundtrip `val_bpb` `2.525238`
  - roundtrip delta `+0.002154`
  - step time about `0.93s`
- Read:
  - this is better than the `1280` midpoint and better than baseline.
  - it still loses to `8L x MLP3` on quality, and to `7L x MLP3` on bytes.
  - useful as another point on the frontier, but not the new lead candidate.
- Decision: KEEP as tertiary point

## Revised Ranking

- 1. `8L x 512`, `MLP_MULT=3`: best raw local quality, still under the 16 MB local export budget.
- 2. `7L x 512`, `MLP_MULT=3`: best size-aware alternative so far.
- 3. `8L x 512`, `MLP_HIDDEN_DIM=1408`: middle point on the frontier.
- 4. `8L x 512`, `MLP_HIDDEN_DIM=1280`: smaller but weaker than `7L x MLP3`.
- 5. baseline `9L x 512`, `MLP_MULT=2`.
- Rejects: `9L x 512`, `MLP_MULT=3`.

## Export Frontier

- Goal: compare baseline export vs `fp16_embed + int6 4..5 all` on identical saved checkpoints for the leading architecture candidates.
- `8L x MLP3`:
  - baseline export: artifact `9,780,415`, roundtrip `val_bpb` `2.519009`, delta `+0.000528`
  - `q45` export: artifact `8,859,177`, roundtrip `val_bpb` `2.517730`, delta `-0.000751`
  - Read: for this architecture, the size-saving export is strictly better locally; it cuts about `0.92 MB` and slightly improves roundtrip validation.
- `7L x MLP3`:
  - baseline export: artifact `8,604,839`, roundtrip `val_bpb` `2.530273`, delta `+0.001842`
  - `q45` export: artifact `7,685,145`, roundtrip `val_bpb` `2.531579`, delta `+0.003147`
  - Read: for this architecture, the same export hurts quality enough that the bytes saved do not look worth it.
- `8L x hidden=1408`:
  - baseline export: artifact `9,148,827`, roundtrip `val_bpb` `2.525238`, delta `+0.002154`
  - `q45` export: artifact `8,310,420`, roundtrip `val_bpb` `2.526124`, delta `+0.003041`
  - Read: same pattern as `7L x MLP3`; export saves bytes but worsens roundtrip quality.

## Current Best Pairings

- Quality leader: `8L x 512`, `MLP_MULT=3` with `fp16_embed + int6 4..5 all`.
- Size-aware leader: `7L x 512`, `MLP_MULT=3` with baseline export.
- The export recipe is not universally good; it appears to interact positively only with the `8L x MLP3` checkpoint among the candidates tested so far.

## Stability Check

- Goal: test the two lead pairings across additional seeds on the same medium local subset.
- Added runs:
  - `8L x MLP3 + q45` with seeds `2024` and `7`
  - `7L x MLP3 + baseline export` with seeds `2024` and `7`
- Per-seed roundtrip `val_bpb`:
  - `8L x MLP3 + q45`: `2.519009`, `2.519216`, `2.527632`
  - `7L x MLP3 + baseline`: `2.530273`, `2.508260`, `2.508246`
- Three-seed averages:
  - `8L x MLP3 + q45`:
    - mean artifact `9,147,476`
    - mean float `val_bpb` `2.521886`
    - mean roundtrip `val_bpb` `2.521952`
    - mean roundtrip delta `+0.000066`
  - `7L x MLP3 + baseline`:
    - mean artifact `8,766,996`
    - mean float `val_bpb` `2.514485`
    - mean roundtrip `val_bpb` `2.515593`
    - mean roundtrip delta `+0.001108`
- Read:
  - the original `8L x MLP3 + q45` lead was not stable enough across seeds.
  - `7L x MLP3 + baseline export` is now the stronger average performer on this local protocol, while also keeping a smaller artifact.
  - `8L x MLP3 + q45` still looks viable, but now as a high-variance alternative rather than the default best point.

## Updated Ranking

- 1. `7L x 512`, `MLP_MULT=3`, baseline export: best average local result so far.
- 2. `8L x 512`, `MLP_MULT=3`, `q45` export: stronger on some seeds, but less stable.
- 3. `8L x 512`, `MLP_HIDDEN_DIM=1408`, baseline export.
- 4. `8L x 512`, `MLP_HIDDEN_DIM=1280`, baseline export.
- 5. baseline `9L x 512`, `MLP_MULT=2`.
- Rejects: `9L x 512`, `MLP_MULT=3`.

## Longer-Run Check

- Goal: test whether the `7L x MLP3` lead survives at `100` steps and compare it directly with the `8L x MLP3 + q45` pairing on the same longer schedule.
- Setup:
  - dataset `fineweb10B_sp1024_localeval`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=32768`
  - `TRAIN_SEQ_LEN=256`
  - `VAL_BATCH_SIZE=65536`
  - seed `1337`
- Results:
  - baseline `9L x 512`, `MLP_MULT=2`:
    - artifact `9,408,546`
    - float `val_bpb` `2.201398`
    - roundtrip `val_bpb` `2.204133`
    - roundtrip delta `+0.002736`
  - `7L x 512`, `MLP_MULT=3`, baseline export:
    - artifact `9,585,437`
    - float `val_bpb` `2.197126`
    - roundtrip `val_bpb` `2.199690`
    - roundtrip delta `+0.002563`
  - `8L x 512`, `MLP_MULT=3`, `q45` export:
    - artifact `9,511,534`
    - float `val_bpb` `2.190452`
    - roundtrip `val_bpb` `2.195750`
    - roundtrip delta `+0.005298`
- Read:
  - both MLP-heavy variants still beat the baseline once trained longer.
  - on this `100`-step schedule, `8L x MLP3 + q45` overtakes `7L x MLP3` on both float and roundtrip quality while also ending up slightly smaller.
  - the main remaining caveat is export sensitivity: `8L x MLP3 + q45` has the worst roundtrip delta of the three, so its win depends on the better-trained float checkpoint more than on a gentle export path.
  - the local frontier is now split by protocol: `7L x MLP3` looked best on the short multi-seed screen, while `8L x MLP3 + q45` looks best on the longer single-seed screen.
- Decision: KEEP both frontier points; promote `8L x MLP3 + q45` back to the lead candidate for longer local runs

## Current Working Read

- 1. `8L x 512`, `MLP_MULT=3`, baseline export: best current local candidate after re-checking export policy on the trained `100`-step checkpoints.
- 2. `7L x 512`, `MLP_MULT=3`, baseline export: smaller fallback and still the lower-risk option on export robustness.
- 3. `8L x 512`, `MLP_MULT=3`, `q45` export: still useful as a compression lever, but no longer the best local pairing for this architecture.
- 4. baseline `9L x 512`, `MLP_MULT=2`: now clearly behind both MLP-heavy candidates on the longer local schedule.
- Open question: whether the `8L x MLP3` local lead with baseline export survives when moved closer to the real target regime and larger-scale data/throughput constraints.

## Longer-Run Stability Check

- Goal: test whether the `8L x MLP3 + q45` lead at `100` steps survives a second seed.
- Added runs:
  - `7L x 512`, `MLP_MULT=3`, baseline export, seed `2024`
  - `8L x 512`, `MLP_MULT=3`, `q45` export, seed `2024`
- Per-seed results:
  - `7L x MLP3`, seed `2024`:
    - artifact `9,492,730`
    - float `val_bpb` `2.194981`
    - roundtrip `val_bpb` `2.196535`
    - roundtrip delta `+0.001554`
  - `8L x MLP3 + q45`, seed `2024`:
    - artifact `9,393,006`
    - float `val_bpb` `2.188816`
    - roundtrip `val_bpb` `2.193580`
    - roundtrip delta `+0.004764`
- Two-seed `100`-step averages:
  - `7L x MLP3`, baseline export:
    - mean artifact `9,539,084`
    - mean float `val_bpb` `2.196054`
    - mean roundtrip `val_bpb` `2.198112`
    - mean roundtrip delta `+0.002059`
  - `8L x MLP3 + q45`:
    - mean artifact `9,452,270`
    - mean float `val_bpb` `2.189634`
    - mean roundtrip `val_bpb` `2.194665`
    - mean roundtrip delta `+0.005031`
- Read:
  - the longer-run `8L x MLP3 + q45` lead survived the second seed.
  - across these two `100`-step seeds, `8L x MLP3 + q45` is better than `7L x MLP3` on both float and roundtrip validation while also averaging slightly smaller artifacts.
  - the main cost is still export sensitivity: its roundtrip delta remains about `2.4x` larger than the `7L` model's.
  - the local frontier is no longer ambiguous on longer runs: `8L x MLP3 + q45` is the lead candidate, while `7L x MLP3` remains the more conservative fallback.
- Decision: KEEP; promote `8L x MLP3 + q45` as the default candidate for the next serious local or CUDA-port-oriented step

## Export Re-check On Trained `8L` Checkpoints

- Goal: verify whether `q45` is actually the right export for the longer-run `8L x MLP3` winner, using export-only evaluation on the saved `100`-step checkpoints.
- Added export-only comparisons on both `8L x MLP3` checkpoints:
  - baseline export
  - `fp16_embed` only
  - existing `q45` results from the training runs
- Seed `1337` checkpoint:
  - baseline export:
    - artifact `10,435,187`
    - roundtrip `val_bpb` `2.193066`
    - roundtrip delta `+0.002614`
  - `fp16_embed` only:
    - artifact `10,788,262`
    - roundtrip `val_bpb` `2.192971`
    - roundtrip delta `+0.002519`
  - `q45` export:
    - artifact `9,511,534`
    - roundtrip `val_bpb` `2.195750`
    - roundtrip delta `+0.005298`
- Seed `2024` checkpoint:
  - baseline export:
    - artifact `10,313,222`
    - roundtrip `val_bpb` `2.191543`
    - roundtrip delta `+0.002727`
  - `fp16_embed` only:
    - artifact `10,669,847`
    - roundtrip `val_bpb` `2.191621`
    - roundtrip delta `+0.002806`
  - `q45` export:
    - artifact `9,393,006`
    - roundtrip `val_bpb` `2.193580`
    - roundtrip delta `+0.004764`
- Two-seed averages for `8L x MLP3`:
  - baseline export:
    - mean artifact `10,374,204`
    - mean roundtrip `val_bpb` `2.192304`
    - mean roundtrip delta `+0.002670`
  - `fp16_embed` only:
    - mean artifact `10,729,054`
    - mean roundtrip `val_bpb` `2.192296`
    - mean roundtrip delta `+0.002663`
  - `q45` export:
    - mean artifact `9,452,270`
    - mean roundtrip `val_bpb` `2.194665`
    - mean roundtrip delta `+0.005031`
- Read:
  - on the trained `100`-step checkpoints, `q45` is no longer the best export policy for `8L x MLP3`.
  - baseline export beats `q45` on roundtrip quality for both seeds while still staying comfortably under the `16 MB` cap.
  - `fp16_embed` only is almost tied with baseline export on quality, but costs about `0.35 MB` more and does not look clearly better.
  - the best current local pairing is therefore `8L x 512`, `MLP_MULT=3`, baseline export.
- Decision: REVISE the lead pairing; keep `8L x MLP3`, drop `q45` as the default export for the current local winner

## Longer-Run Third-Seed Check

- Goal: extend the `100`-step frontier to a third seed using the now-current default pairing for `8L x MLP3`, which is baseline export.
- Added runs:
  - `7L x 512`, `MLP_MULT=3`, baseline export, seed `7`
  - `8L x 512`, `MLP_MULT=3`, baseline export, seed `7`
- Per-seed results:
  - `7L x MLP3`, seed `7`:
    - artifact `9,289,914`
    - float `val_bpb` `2.191032`
    - roundtrip `val_bpb` `2.194246`
    - roundtrip delta `+0.003214`
  - `8L x MLP3`, baseline export, seed `7`:
    - artifact `10,099,419`
    - float `val_bpb` `2.188472`
    - roundtrip `val_bpb` `2.190750`
    - roundtrip delta `+0.002278`
- Three-seed `100`-step averages:
  - `7L x MLP3`, baseline export:
    - mean artifact `9,456,027`
    - mean float `val_bpb` `2.194380`
    - mean roundtrip `val_bpb` `2.196823`
    - mean roundtrip delta `+0.002444`
  - `8L x MLP3`, baseline export:
    - mean artifact `10,282,609`
    - mean float `val_bpb` `2.189247`
    - mean roundtrip `val_bpb` `2.191786`
    - mean roundtrip delta `+0.002540`
- Read:
  - the `8L x MLP3` lead survives the third `100`-step seed once evaluated with the corrected baseline export policy.
  - the longer-run quality gap is now consistent: `8L` wins by about `0.0050` roundtrip `val_bpb` on average.
  - the price is modest on this local protocol: about `0.83 MB` more artifact bytes than `7L`, while both remain well below the `16 MB` cap.
  - export robustness between the two is now much closer than it looked under `q45`; the mean roundtrip deltas are within about `0.00010`.
- Decision: KEEP; the current default local candidate remains `8L x 512`, `MLP_MULT=3`, baseline export

## Updated Working Ranking

- 1. `8L x 512`, `MLP_MULT=3`, baseline export: best three-seed `100`-step local result so far.
- 2. `7L x 512`, `MLP_MULT=3`, baseline export: smaller fallback with slightly better mean export robustness.
- 3. `8L x 512`, `MLP_MULT=3`, `q45` export: compression-focused variant, but no longer the best quality/size pairing locally.
- 4. baseline `9L x 512`, `MLP_MULT=2`.

## Longer-Schedule Check

- Goal: push the two lead models to a less toy local budget with the same medium subset, same seed, and baseline export.
- Setup:
  - dataset `fineweb10B_sp1024_localeval`
  - `ITERATIONS=200`
  - `TRAIN_BATCH_TOKENS=32768`
  - `TRAIN_SEQ_LEN=256`
  - `VAL_BATCH_SIZE=65536`
  - seed `1337`
- Results:
  - `7L x 512`, `MLP_MULT=3`, baseline export:
    - artifact `9,850,943`
    - float `val_bpb` `2.378463`
    - roundtrip `val_bpb` `2.377216`
    - roundtrip delta `-0.001247`
  - `8L x 512`, `MLP_MULT=3`, baseline export:
    - artifact `9,327,587`
    - float `val_bpb` `2.164519`
    - roundtrip `val_bpb` `2.176098`
    - roundtrip delta `+0.011579`
- Read:
  - the longer schedule strongly favors `8L x MLP3`; it improves substantially versus its `100`-step results.
  - `7L x MLP3` regresses badly on this run relative to its `100`-step behavior, which suggests either overfitting or increased instability on the tiny local protocol.
  - even with the larger roundtrip delta, the `8L` model's absolute roundtrip quality is far better than the `7L` result here.
  - the artifact comparison also flipped in `8L`'s favor on this run, likely because the compressed payload size is sensitive to the learned weights rather than just the raw parameter count.
- Decision: KEEP; `8L x 512`, `MLP_MULT=3`, baseline export remains the default local candidate and looks stronger, not weaker, at the longer schedule

## Longer-Schedule Seed Check

- Goal: test whether the strong `200`-step `8L` result survives a second seed and compare it directly against `7L` on the same schedule.
- Added runs:
  - `8L x 512`, `MLP_MULT=3`, baseline export, seed `2024`
  - `7L x 512`, `MLP_MULT=3`, baseline export, seed `2024`
- Seed `2024` results:
  - `8L x MLP3`, baseline export:
    - artifact `10,369,998`
    - float `val_bpb` `2.316395`
    - roundtrip `val_bpb` `2.320305`
    - roundtrip delta `+0.003910`
  - `7L x MLP3`, baseline export:
    - artifact `10,229,696`
    - float `val_bpb` `2.360039`
    - roundtrip `val_bpb` `2.359558`
    - roundtrip delta `-0.000481`
- Two-seed `200`-step averages:
  - `8L x MLP3`, baseline export:
    - mean artifact `9,848,792`
    - mean float `val_bpb` `2.240457`
    - mean roundtrip `val_bpb` `2.248202`
    - mean roundtrip delta `+0.007745`
  - `7L x MLP3`, baseline export:
    - mean artifact `10,040,320`
    - mean float `val_bpb` `2.369251`
    - mean roundtrip `val_bpb` `2.368387`
    - mean roundtrip delta `-0.000864`
- Read:
  - the large `200`-step quality gap in favor of `8L x MLP3` survives the second seed.
  - `7L x MLP3` remains more export-robust on this protocol, but its absolute quality is now clearly behind.
  - average artifact size at `200` steps is also slightly better for `8L`, so the current local winner is not paying a byte penalty for the extra layer depth on these trained checkpoints.
  - the real remaining concern is no longer model ranking; it is export sensitivity on the stronger `8L` checkpoints, where roundtrip degradation is still materially larger than on `7L`.
- Decision: KEEP; `8L x 512`, `MLP_MULT=3`, baseline export remains the default candidate, and export-policy refinement is now the highest-value next step

## Export Re-check On Trained `200`-Step `8L` Checkpoints

- Goal: test whether a gentler export can reduce roundtrip damage on the stronger `8L x MLP3` checkpoints without threatening the size budget.
- Added export-only comparisons on both saved `200`-step `8L` checkpoints with `QUANT_FP16_EMBED=1`.
- Seed `1337` checkpoint:
  - baseline export:
    - artifact `9,327,587`
    - roundtrip `val_bpb` `2.176098`
    - roundtrip delta `+0.011579`
  - `fp16_embed` export:
    - artifact `9,736,998`
    - roundtrip `val_bpb` `2.175953`
    - roundtrip delta `+0.011433`
- Seed `2024` checkpoint:
  - baseline export:
    - artifact `10,369,998`
    - roundtrip `val_bpb` `2.320305`
    - roundtrip delta `+0.003910`
  - `fp16_embed` export:
    - artifact `10,735,058`
    - roundtrip `val_bpb` `2.319833`
    - roundtrip delta `+0.003438`
- Two-seed `200`-step averages for `8L x MLP3`:
  - baseline export:
    - mean artifact `9,848,792`
    - mean roundtrip `val_bpb` `2.248202`
    - mean roundtrip delta `+0.007745`
  - `fp16_embed` export:
    - mean artifact `10,236,028`
    - mean roundtrip `val_bpb` `2.247893`
    - mean roundtrip delta `+0.007436`
- Read:
  - `fp16_embed` gives a small but consistent roundtrip improvement on both trained `200`-step `8L` checkpoints.
  - the byte cost is modest, about `0.39 MB` on average, and still leaves a wide margin under the `16 MB` cap.
  - this is not a dramatic gain, but it is the first export refinement on the `200`-step winner that moves in the right direction on both seeds.
- Decision: REVISE the default export for the current local winner to `8L x 512`, `MLP_MULT=3`, `fp16_embed`

## Current Working Read

- 1. `8L x 512`, `MLP_MULT=3`, baseline export: best current pairing on the harder full-shard proxy after the export-only re-check.
- 2. `8L x 512`, `MLP_MULT=3`, `fp16_embed`: still useful on the smaller proxy, but not the better export on full-shard.
- 3. `7L x 512`, `MLP_MULT=3`, baseline export: fallback with similar roundtrip robustness, but worse absolute quality.
- Open question: whether the `8L` lead survives on a longer schedule over the harder full-shard proxy.

## Full-Shard Check

- Goal: replace the tiny `localeval` proxy with the full local shard export and see whether the current lead survives on a much heavier validation set.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=32768`
  - `TRAIN_SEQ_LEN=256`
  - `VAL_BATCH_SIZE=65536`
  - seed `1337`
- Results:
  - `7L x 512`, `MLP_MULT=3`, baseline export:
    - artifact `9,425,680`
    - float `val_bpb` `2.257823`
    - roundtrip `val_bpb` `2.260052`
    - roundtrip delta `+0.002229`
  - `8L x 512`, `MLP_MULT=3`, `fp16_embed`:
    - artifact `10,688,612`
    - float `val_bpb` `2.250891`
    - roundtrip `val_bpb` `2.252889`
    - roundtrip delta `+0.001998`
- Read:
  - the `8L x MLP3` lead survives the harder full-shard proxy.
  - the quality gap is smaller than on the tiny `localeval` subset, but it still favors `8L` on both float and roundtrip validation.
  - unlike some of the earlier subset results, `8L` also has the better roundtrip delta here, so the full-shard check reduces the concern that its export quality is only winning by luck on a tiny slice.
  - the artifact cost is about `1.26 MB`, which is still comfortably inside the `16 MB` local budget.
- Decision: KEEP; `8L x 512`, `MLP_MULT=3`, `fp16_embed` remains the default local candidate on the harder proxy too

## Full-Shard Seed Check

- Goal: test whether the full-shard `8L` lead survives a second seed on the same harder local proxy.
- Added runs:
  - `7L x 512`, `MLP_MULT=3`, baseline export, seed `2024`
  - `8L x 512`, `MLP_MULT=3`, `fp16_embed`, seed `2024`
- Seed `2024` results:
  - `7L x MLP3`, baseline export:
    - artifact `9,550,801`
    - float `val_bpb` `2.254116`
    - roundtrip `val_bpb` `2.256171`
    - roundtrip delta `+0.002055`
  - `8L x MLP3`, `fp16_embed`:
    - artifact `10,578,413`
    - float `val_bpb` `2.251583`
    - roundtrip `val_bpb` `2.253833`
    - roundtrip delta `+0.002250`
- Two-seed full-shard averages:
  - `7L x MLP3`, baseline export:
    - mean artifact `9,488,240`
    - mean float `val_bpb` `2.255969`
    - mean roundtrip `val_bpb` `2.258112`
    - mean roundtrip delta `+0.002142`
  - `8L x MLP3`, `fp16_embed`:
    - mean artifact `10,633,512`
    - mean float `val_bpb` `2.251237`
    - mean roundtrip `val_bpb` `2.253361`
    - mean roundtrip delta `+0.002124`
- Read:
  - the `8L x MLP3` lead survives the second seed on the full-shard proxy too.
  - the gap is now narrow but consistent: about `0.0048` float `val_bpb` and `0.0048` roundtrip `val_bpb` in favor of `8L`.
  - roundtrip robustness is effectively tied on the harder proxy, so the current local preference for `8L` is no longer relying on a quality-vs-export tradeoff.
  - the main open question on full-shard is now not model ranking but whether `fp16_embed` is actually the best export for the winning `8L` checkpoints.
- Decision: KEEP; `8L x 512`, `MLP_MULT=3`, `fp16_embed` remains the default local candidate on the harder proxy

## Export Re-check On Full-Shard `8L` Checkpoints

- Goal: verify whether `fp16_embed` is actually the right export for the winning `8L x MLP3` checkpoints on the harder full-shard proxy.
- Export-only comparisons on the same trained `8L` full-shard checkpoints:
  - seed `1337`:
    - baseline export:
      - artifact `10,336,032`
      - roundtrip `val_bpb` `2.252926`
      - roundtrip delta `+0.002035`
    - `fp16_embed` export:
      - artifact `10,688,612`
      - roundtrip `val_bpb` `2.252889`
      - roundtrip delta `+0.001998`
  - seed `2024`:
    - baseline export:
      - artifact `10,220,396`
      - roundtrip `val_bpb` `2.253769`
      - roundtrip delta `+0.002186`
    - `fp16_embed` export:
      - artifact `10,578,413`
      - roundtrip `val_bpb` `2.253833`
      - roundtrip delta `+0.002250`
- Two-seed full-shard averages for `8L x MLP3`:
  - baseline export:
    - mean artifact `10,278,214`
    - mean roundtrip `val_bpb` `2.253347`
    - mean roundtrip delta `+0.002110`
  - `fp16_embed` export:
    - mean artifact `10,633,512`
    - mean roundtrip `val_bpb` `2.253361`
    - mean roundtrip delta `+0.002124`
- Read:
  - on the harder full-shard proxy, baseline export and `fp16_embed` are effectively tied.
  - the tiny average edge actually goes to baseline export, while also saving about `0.36 MB`.
  - that means the earlier `fp16_embed` preference looks specific to the smaller proxy, not a robust win on the harder local protocol.
- Decision: REVISE the harder-proxy default export back to baseline for `8L x 512`, `MLP_MULT=3`

## Longer Full-Shard Check

- Goal: raise the harder proxy to a less toy training budget by pushing the winning `8L` full-shard configuration to `200` steps.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=200`
  - `TRAIN_BATCH_TOKENS=32768`
  - `TRAIN_SEQ_LEN=256`
  - `VAL_BATCH_SIZE=65536`
  - seed `1337`
  - config `8L x 512`, `MLP_MULT=3`, baseline export
- Result:
  - artifact `11,157,651`
  - float `val_bpb` `2.071853`
  - roundtrip `val_bpb` `2.073611`
  - roundtrip delta `+0.001758`
- Read:
  - the full-shard `8L` model improves materially when given the longer schedule.
  - unlike some of the earlier small-proxy longer runs, the roundtrip degradation here stays small rather than blowing up.
  - this is now the strongest single local result on the branch, because it combines the harder proxy with a longer schedule and still stays well under the `16 MB` budget.
- Decision: KEEP; `8L x 512`, `MLP_MULT=3`, baseline export remains the default candidate, and the next check should be the matched `7L` run on the same full-shard `200`-step schedule

## Paired Longer Full-Shard Comparison

- Goal: run the matched `7L` control on the same full-shard `200`-step schedule so the stronger `8L` result has a direct comparison point.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=200`
  - `TRAIN_BATCH_TOKENS=32768`
  - `TRAIN_SEQ_LEN=256`
  - `VAL_BATCH_SIZE=65536`
  - seed `1337`
- Results:
  - `8L x 512`, `MLP_MULT=3`, baseline export:
    - artifact `11,157,651`
    - float `val_bpb` `2.071853`
    - roundtrip `val_bpb` `2.073611`
    - roundtrip delta `+0.001758`
  - `7L x 512`, `MLP_MULT=3`, baseline export:
    - artifact `10,093,519`
    - float `val_bpb` `2.085779`
    - roundtrip `val_bpb` `2.088423`
    - roundtrip delta `+0.002643`
- Read:
  - the harder-proxy longer-schedule comparison still favors `8L x MLP3`.
  - the quality margin is now clear on the strongest local protocol so far: about `0.014` float `val_bpb` and `0.015` roundtrip `val_bpb` in favor of `8L`.
  - `8L` is not only better in absolute quality; on this run it also has the smaller roundtrip delta.
  - the cost is about `1.06 MB` more artifact bytes, which is still far below the `16 MB` cap.
- Decision: KEEP; `8L x 512`, `MLP_MULT=3`, baseline export remains the default local candidate on the strongest protocol tested so far

## Longer Full-Shard Seed Check

- Goal: test whether the paired full-shard `200`-step result survives a second seed on the same strongest local protocol.
- Seed `2024` results:
  - `7L x 512`, `MLP_MULT=3`, baseline export:
    - artifact `10,372,370`
    - float `val_bpb` `2.086906`
    - roundtrip `val_bpb` `2.088153`
    - roundtrip delta `+0.001247`
  - `8L x 512`, `MLP_MULT=3`, baseline export:
    - artifact `10,634,342`
    - float `val_bpb` `2.050867`
    - roundtrip `val_bpb` `2.054471`
    - roundtrip delta `+0.003604`
- Two-seed full-shard `200`-step averages:
  - `7L x MLP3`, baseline export:
    - mean artifact `10,232,944`
    - mean float `val_bpb` `2.086343`
    - mean roundtrip `val_bpb` `2.088288`
    - mean roundtrip delta `+0.001945`
  - `8L x MLP3`, baseline export:
    - mean artifact `10,895,996`
    - mean float `val_bpb` `2.061360`
    - mean roundtrip `val_bpb` `2.064041`
    - mean roundtrip delta `+0.002681`
- Read:
  - the `8L x MLP3` lead survives the second seed on the strongest local protocol too.
  - averaged over two full-shard `200`-step seeds, `8L` is better by about `0.025` float `val_bpb` and `0.024` roundtrip `val_bpb`.
  - the price is about `0.66 MB` more artifact bytes, still comfortably below the `16 MB` cap.
  - `7L` keeps a somewhat gentler roundtrip delta, but the absolute quality gap is now large enough that the ranking itself does not look ambiguous anymore.
- Decision: KEEP; `8L x 512`, `MLP_MULT=3`, baseline export is the clear local leader on the strongest protocol tested so far

## Export Re-check On Full-Shard `200`-Step `8L` Checkpoints

- Goal: verify whether `fp16_embed` improves the strongest local `8L` checkpoints, or whether baseline export remains the better choice even at the longer full-shard schedule.
- Export-only comparisons on the same trained `8L` full-shard `200`-step checkpoints:
  - seed `1337`:
    - baseline export:
      - artifact `11,157,651`
      - roundtrip `val_bpb` `2.073611`
      - roundtrip delta `+0.001758`
    - `fp16_embed` export:
      - artifact `11,497,192`
      - roundtrip `val_bpb` `2.073687`
      - roundtrip delta `+0.001834`
  - seed `2024`:
    - baseline export:
      - artifact `10,634,342`
      - roundtrip `val_bpb` `2.054471`
      - roundtrip delta `+0.003604`
    - `fp16_embed` export:
      - artifact `10,986,549`
      - roundtrip `val_bpb` `2.054405`
      - roundtrip delta `+0.003539`
- Two-seed full-shard `200`-step averages for `8L x MLP3`:
  - baseline export:
    - mean artifact `10,895,996`
    - mean roundtrip `val_bpb` `2.064041`
    - mean roundtrip delta `+0.002681`
  - `fp16_embed` export:
    - mean artifact `11,241,870`
    - mean roundtrip `val_bpb` `2.064046`
    - mean roundtrip delta `+0.002686`
- Read:
  - on the strongest local protocol, `fp16_embed` is effectively a wash.
  - the tiny average edge stays with baseline export, while also saving about `0.35 MB`.
  - this makes the export recommendation consistent across the harder full-shard proxy: baseline export is the right default for the winning `8L` model.
- Decision: KEEP baseline export as the default for `8L x 512`, `MLP_MULT=3` on the strongest local protocol

## Size-Trim Check

- Goal: test whether the winning `8L` family can give back some MLP width without losing its full-shard edge.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=32768`
  - `TRAIN_SEQ_LEN=256`
  - `VAL_BATCH_SIZE=65536`
  - seed `1337`
  - config `8L x 512`, `MLP_HIDDEN_DIM=1408`, baseline export
- Result:
  - artifact `10,097,204`
  - float `val_bpb` `2.245723`
  - roundtrip `val_bpb` `2.247271`
  - roundtrip delta `+0.001548`
- Read:
  - this is the first size-trimmed `8L` result that clearly matters.
  - on the full-shard `100`-step proxy, `8L hidden=1408` beats the current `8L x MLP3` result on both float and roundtrip quality while also saving about `0.24 MB` versus baseline-export `8L x MLP3`.
  - it also improves the roundtrip delta, so this is not just a bytes trade; it is a better quality/size point on this protocol.
- Decision: KEEP as a new frontier point; confirm with another seed before promoting it over `8L x MLP3` globally

## Size-Trim Seed Check

- Goal: test whether the promising `8L hidden=1408` full-shard result survives a second seed.
- Seed `2024` result:
  - artifact `8,290,997`
  - float `val_bpb` `2.367439`
  - roundtrip `val_bpb` `2.373193`
  - roundtrip delta `+0.005754`
- Two-seed averages for `8L hidden=1408`:
  - mean artifact `9,194,100`
  - mean float `val_bpb` `2.306581`
  - mean roundtrip `val_bpb` `2.310232`
  - mean roundtrip delta `+0.003651`
- Read:
  - the first-seed win for `8L hidden=1408` does not survive a second seed.
  - averaged over two full-shard `100`-step seeds, this point is clearly worse than the current `8L x MLP3` frontier.
  - the big artifact drop on seed `2024` is not a free win; it came with a large quality regression.
- Decision: REJECT as the new default; keep `8L hidden=1408` only as evidence that aggressive trimming becomes unstable on the harder proxy

## Milder Size-Trim Check

- Goal: test a smaller cut from the winning `8L x MLP3` point to find out whether there is a gentler trim boundary than `1408`.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=32768`
  - `TRAIN_SEQ_LEN=256`
  - `VAL_BATCH_SIZE=65536`
  - seed `1337`
  - config `8L x 512`, `MLP_HIDDEN_DIM=1472`, baseline export
- Result:
  - artifact `10,311,217`
  - float `val_bpb` `2.247205`
  - roundtrip `val_bpb` `2.249639`
  - roundtrip delta `+0.002434`
- Read:
  - this is much better behaved than the `1408` trim, but it still does not beat the current `8L x MLP3` full-shard result.
  - compared with `8L x MLP3` on the same protocol, it saves about `0.11 MB` but loses about `0.0036` float `val_bpb` and `0.0037` roundtrip `val_bpb`.
  - that is a real tradeoff, not a free improvement, so it is not strong enough to justify promotion or even a second-seed confirmation right now.
- Decision: KEEP as a secondary size-aware point, but retain `8L x MLP3` as the lead

## Hard-Proxy `9L x MLP3` Re-check

- Goal: verify whether the earlier rejection of `9L x 512`, `MLP_MULT=3` still holds on the harder full-shard proxy.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=32768`
  - `TRAIN_SEQ_LEN=256`
  - `VAL_BATCH_SIZE=65536`
  - seed `1337`
- Result:
  - artifact `11,011,040`
  - float `val_bpb` `2.274552`
  - roundtrip `val_bpb` `2.278143`
  - roundtrip delta `+0.003591`
- Read:
  - the harder full-shard proxy does not rescue `9L x MLP3`.
  - it is materially worse than the current `8L x MLP3` frontier on both quality and bytes.
  - this confirms that adding the extra layer back while keeping the wider MLP is not the direction to pursue further.
- Decision: REJECT

## Narrower Size-Trim Check

- Goal: test an even milder trim than `1472` to see whether there is a narrow quality/size sweet spot just below the winning `MLP3` setting.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=32768`
  - `TRAIN_SEQ_LEN=256`
  - `VAL_BATCH_SIZE=65536`
  - seed `1337`
  - config `8L x 512`, `MLP_HIDDEN_DIM=1504`, baseline export
- Result:
  - artifact `10,411,128`
  - float `val_bpb` `2.247331`
  - roundtrip `val_bpb` `2.249236`
  - roundtrip delta `+0.001905`
- Read:
  - this is a cleaner compromise than `1472`, and it does more than just save bytes.
  - against the current full-shard `100`-step `8L x MLP3` point, it improves float `val_bpb` by about `0.0036`, improves roundtrip `val_bpb` by about `0.0037`, improves roundtrip delta slightly, and saves about `0.28 MB` versus the training-run `fp16_embed` export path.
  - even against the export-only baseline-export re-check on the same `8L x MLP3` checkpoint, it is still better on float and roundtrip quality while staying only about `75 KB` larger.
  - this makes `1504` the first trimmed `8L` point that may actually displace `MLP3`, not just act as a fallback.
- Decision: KEEP as a new frontier candidate; confirm with a second seed before promoting it over `8L x 512`, `MLP_MULT=3`

## Narrower Size-Trim Seed Check

- Goal: test whether the promising `8L hidden=1504` full-shard result survives a second seed.
- Seed `2024` result:
  - artifact `8,149,608`
  - float `val_bpb` `2.435804`
  - roundtrip `val_bpb` `2.441595`
  - roundtrip delta `+0.005790`
- Two-seed averages for `8L hidden=1504`:
  - mean artifact `9,280,368`
  - mean float `val_bpb` `2.341567`
  - mean roundtrip `val_bpb` `2.345415`
  - mean roundtrip delta `+0.003848`
- Read:
  - the `1504` point does not survive a second seed either.
  - like the `1408` trim, it can look excellent on one seed and collapse on another, which makes it unsafe to promote as the new local leader.
  - the low artifact on seed `2024` comes with a large quality regression, so this is not a genuine free-compression result.
- Decision: REJECT as the new default; keep `8L x 512`, `MLP_MULT=3`, baseline export as the lead

## Hadamard Export Smoke Test

- Goal: try a low-interference export-path novelty experiment, block Hadamard rotation before quantization, on the strongest existing `8L` full-shard checkpoint.
- Setup:
  - export-only on `fullshard_8l_mlp3x_200`
  - `QUANT_HADAMARD_BLOCK_SIZE=128`
  - baseline int8 export otherwise unchanged
- Result:
  - artifact `11,190,880`
  - roundtrip `val_bpb` `2.074246`
  - roundtrip delta `+0.002393`
- Baseline comparison on the same checkpoint:
  - artifact `11,157,651`
  - roundtrip `val_bpb` `2.073611`
  - roundtrip delta `+0.001758`
- Read:
  - the first Hadamard export variant is a miss on the strongest checkpoint.
  - it slightly worsens roundtrip quality and slightly increases artifact bytes.
  - the idea is still cheap enough that one smaller block-size variant is worth a last check, but this exact `128`-block setting does not help.
- Decision: REJECT `hadamard_block=128`

## Hadamard Export Follow-up

- Goal: give the Hadamard export idea one last cheap chance with a smaller block size.
- Setup:
  - export-only on `fullshard_8l_mlp3x_200`
  - `QUANT_HADAMARD_BLOCK_SIZE=64`
- Result:
  - artifact `11,190,784`
  - roundtrip `val_bpb` `2.074578`
  - roundtrip delta `+0.002725`
- Comparison on the same checkpoint:
  - baseline export: artifact `11,157,651`, roundtrip `2.073611`, delta `+0.001758`
  - Hadamard `128`: artifact `11,190,880`, roundtrip `2.074246`, delta `+0.002393`
- Read:
  - the smaller block size is worse than the already-bad `128` variant.
  - at least on the current strongest checkpoint, this rotation path is not improving quantization quality and is not helping bytes either.
- Decision: REJECT `hadamard_block=64`; kill the Hadamard line for this branch

## MSE Clip-Search Export Check

- Goal: test a small GPTQ-lite-inspired export refinement by searching a short grid of clip scales instead of using one fixed percentile clip.
- Setup:
  - export-only on `fullshard_8l_mlp3x_200`
  - `QUANT_CLIP_SEARCH_STEPS=5`
- Result:
  - artifact `11,163,478`
  - roundtrip `val_bpb` `2.073617`
  - roundtrip delta `+0.001764`
- Baseline comparison on the same checkpoint:
  - artifact `11,157,651`
  - roundtrip `val_bpb` `2.073611`
  - roundtrip delta `+0.001758`
- Read:
  - this is effectively a tie, but not a winning tie.
  - it is marginally worse than the current baseline export and slightly larger in bytes.
  - so this simple clip-search variant does not justify replacing the current export path.
- Decision: REJECT `clip_search_steps=5`

## Differential Attention Smoke Test

- Goal: wire in a novel attention path without disturbing the current branch leader, then verify it runs end-to-end before spending a longer local training run on it.
- Setup:
  - new trainer knobs: `ATTN_MODE=diff`, `DIFF_ATTN_LAMBDA_INIT=0.5`
  - smoke config on `fineweb10B_sp1024_smoke`
  - baseline shape otherwise unchanged from the earlier smoke protocol
- Result:
  - artifact `6,890,464`
  - model params `20,598,928`
  - float `val_bpb` `11.038489`
  - roundtrip `val_bpb` `11.158883`
  - roundtrip delta `+0.120394`
- Baseline smoke comparison:
  - baseline artifact `5,098,731`
  - baseline roundtrip `val_bpb` `11.154153`
  - baseline roundtrip delta `+0.139104`
- Read:
  - the Differential Attention path is runnable in the MLX harness, which was the only requirement for this smoke step.
  - it increases attention parameter bytes substantially, pushing the smoke artifact up by about `1.79 MB`.
  - quality is not catastrophically broken, but this is not a free upgrade and needs a real directional run to justify the extra size.
- Decision: KEEP only as runnable prototype plumbing; require a short local training run before spending more effort

## Differential Attention Localeval Probe

- Goal: test whether Differential Attention can earn its extra bytes on the current winning local family instead of only proving that the code runs.
- Setup:
  - config `8L x 512`, `MLP_MULT=3`, baseline export
  - `ATTN_MODE=diff`, `DIFF_ATTN_LAMBDA_INIT=0.5`
  - `50` steps on `fineweb10B_sp1024_localeval`
- Result:
  - artifact `13,076,113`
  - model params `22,562,944`
  - float `val_bpb` `2.688673`
  - roundtrip `val_bpb` `2.690350`
  - roundtrip delta `+0.001676`
- Baseline comparison on the same local protocol:
  - baseline artifact `9,780,000`
  - baseline model params `19,417,152`
  - baseline float `val_bpb` `2.518481`
  - baseline roundtrip `val_bpb` `2.519009`
  - baseline roundtrip delta `+0.000528`
- Read:
  - this is not a marginal miss; it is clearly worse than the established `8L x 512`, `MLP_MULT=3` baseline on both float and roundtrip quality.
  - the artifact also grows by about `3.30 MB`, so the novelty is paying a large byte cost for worse local quality.
  - the simple `diff_lambda_init=0.5` Differential Attention variant is therefore not a credible next GPU candidate from this branch.
- Decision: REJECT the current Differential Attention line; revert the trainer back to baseline and move to the next novelty family

## Schedule-Free Smoke Test

- Goal: test a low-interference optimizer novelty by replacing the Adam parts of the Muon+Adam split with a schedule-free variant, while leaving Muon untouched for matrix parameters.
- Setup:
  - `ADAM_MODE=schedulefree`
  - applied only to embeddings and scalar/control tensors
  - smoke config on `fineweb10B_sp1024_smoke`
- Result:
  - artifact `5,114,253`
  - float `val_bpb` `11.008504`
  - roundtrip `val_bpb` `11.141419`
  - roundtrip delta `+0.132915`
- Baseline smoke comparison:
  - baseline artifact `5,098,731`
  - baseline float `val_bpb` `11.015049`
  - baseline roundtrip `val_bpb` `11.154153`
  - baseline roundtrip delta `+0.139104`
- Read:
  - the train/eval view switching works, so the optimizer plumbing is viable in this harness.
  - the smoke result is slightly better than baseline on quality and only trivially larger in bytes.
  - that is enough to justify one short real training run before rejecting the idea.
- Decision: KEEP only as runnable optimizer prototype; require a short `localeval` comparison

## Schedule-Free Localeval Probe

- Goal: test whether the schedule-free optimizer can improve the current winning architecture without touching the model shape or export path.
- Setup:
  - config `8L x 512`, `MLP_MULT=3`, baseline export
  - `ADAM_MODE=schedulefree`
  - `50` steps on `fineweb10B_sp1024_localeval`
- Result:
  - artifact `11,104,710`
  - float `val_bpb` `2.535841`
  - roundtrip `val_bpb` `2.536649`
  - roundtrip delta `+0.000808`
- Baseline comparison on the same local protocol:
  - baseline artifact `9,780,000`
  - baseline float `val_bpb` `2.518481`
  - baseline roundtrip `val_bpb` `2.519009`
  - baseline roundtrip delta `+0.000528`
- Read:
  - the zero-warmup schedule-free variant is a real but modest regression versus the current `8L` baseline.
  - it does not catastrophically fail, which keeps the idea alive long enough for one fairness tweak, but it is not a current win.
  - the unexpectedly larger compressed artifact is another negative, even though the raw int8 payload is unchanged.
- Decision: REVISE once with an optimizer warmup before killing the line

## Schedule-Free Warmup Follow-up

- Goal: give the optimizer line one fair follow-up using the paper's warmup recommendation instead of rejecting the zero-warmup result too quickly.
- Setup:
  - config `8L x 512`, `MLP_MULT=3`, baseline export
  - `ADAM_MODE=schedulefree`
  - `SCHEDULEFREE_WARMUP_STEPS=10`
  - `50` steps on `fineweb10B_sp1024_localeval`
- Result:
  - artifact `10,850,733`
  - float `val_bpb` `2.623256`
  - roundtrip `val_bpb` `2.625565`
  - roundtrip delta `+0.002309`
- Comparison:
  - zero-warmup schedule-free: artifact `11,104,710`, roundtrip `2.536649`
  - baseline `8L x 512`, `MLP_MULT=3`: artifact `9,780,000`, roundtrip `2.519009`
- Read:
  - adding optimizer warmup does not rescue the idea on this protocol; it makes the result much worse.
  - taken together, the two schedule-free runs say the current implementation is not a better local candidate than the established baseline.
  - this is therefore not the point where switching to GPU becomes worthwhile, because the novelty is not winning even on the short local filter.
- Decision: REJECT the current Schedule-Free line; revert the trainer back to baseline before moving to the next novelty family

## GPTQ-Lite Calibration Smoke Check

- Goal: try a more principled export-only calibration pass after the earlier blind clip-search miss, using per-layer input second moments from real data to choose row scales.
- Setup:
  - export-only on `localeval_8l_mlp3x_50`
  - `QUANT_CALIBRATION_BATCHES=2`
  - `QUANT_CALIBRATION_GRID_STEPS=7`
  - diagonal-Hessian weighting only, no retraining
- Result:
  - artifact `9,791,606`
  - float `val_bpb` `2.518481`
  - roundtrip `val_bpb` `2.519005`
  - roundtrip delta `+0.000524`
- Baseline comparison on the same checkpoint:
  - artifact `9,780,415`
  - roundtrip `val_bpb` `2.519009`
  - roundtrip delta `+0.000528`
- Read:
  - this is the first post-quantization novelty on the branch that does not immediately lose.
  - the improvement is extremely small, but it is directionally positive on the cheap proxy.
  - that is enough to justify one stronger full-shard export-only check before deciding whether to keep the code.
- Decision: REVISE; promote only if the stronger full-shard checkpoint also improves

## GPTQ-Lite Full-Shard Check

- Goal: test the calibrated export path on the strongest existing `8L` full-shard checkpoint, which is the right gate for whether the code should stay on this branch.
- Setup:
  - export-only on `fullshard_8l_mlp3x_200`
  - `QUANT_CALIBRATION_BATCHES=2`
  - `QUANT_CALIBRATION_GRID_STEPS=7`
- Result:
  - artifact `11,168,850`
  - float `val_bpb` `2.071853`
  - roundtrip `val_bpb` `2.073612`
  - roundtrip delta `+0.001759`
- Baseline comparison on the same checkpoint:
  - artifact `11,157,651`
  - roundtrip `val_bpb` `2.073611`
  - roundtrip delta `+0.001758`
- Read:
  - the full-shard result is effectively a tie, but the tie breaks the wrong way.
  - the calibrated export is microscopically worse than baseline on the stronger proxy and slightly larger in bytes because the code path adds complexity without reducing payload size.
  - so this diagonal-Hessian GPTQ-lite variant does not justify staying in the trainer as a default or active branch direction.
- Decision: REJECT the current GPTQ-lite calibration line; revert the trainer back to baseline before moving on

## MTP-Lite Smoke Test

- Goal: test a parameter-free multi-token-prediction auxiliary loss before making the trainer more complex or adding extra export-time parameters.
- Setup:
  - `MTP_TOKENS=1`
  - `MTP_WEIGHT=0.5`
  - same one-step smoke protocol as the earlier instrumentation runs
- Result:
  - artifact `5,105,159`
  - float `val_bpb` `10.661517`
  - roundtrip `val_bpb` `10.799289`
  - roundtrip delta `+0.137772`
- Baseline smoke comparison:
  - baseline artifact `5,098,731`
  - float `val_bpb` `11.015049`
  - roundtrip `val_bpb` `11.154153`
  - roundtrip delta `+0.139104`
- Read:
  - the auxiliary-loss plumbing works and does not change model parameter count.
  - on the tiny smoke proxy, this looked surprisingly strong and clearly deserved one real run.
- Decision: REVISE on a real `localeval` comparison before trusting the smoke signal

## MTP-Lite Localeval Probe

- Goal: test whether the promising smoke result survives a real local comparison on the current `8L x 512`, `MLP_MULT=3` leader.
- Setup:
  - config `8L x 512`, `MLP_MULT=3`, baseline export
  - `MTP_TOKENS=1`
  - `MTP_WEIGHT=0.5`
  - `50` steps on `fineweb10B_sp1024_localeval`
- Result:
  - artifact `11,064,774`
  - float `val_bpb` `3.118047`
  - roundtrip `val_bpb` `3.117746`
  - roundtrip delta `-0.000301`
- Baseline comparison on the same local protocol:
  - baseline artifact `9,780,000`
  - float `val_bpb` `2.518481`
  - roundtrip `val_bpb` `2.519009`
  - roundtrip delta `+0.000528`
- Read:
  - the smoke result does not transfer at all.
  - this is a very large quality regression versus the current local leader, even though the exported model shape is unchanged.
  - the most likely explanation is that the auxiliary loss is overweighted rather than that the concept is impossible, so one lower-weight follow-up is the maximum reasonable retry.
- Decision: REVISE once with a much smaller auxiliary weight

## MTP-Lite Weight Follow-up

- Goal: check whether the MTP-lite idea is salvageable with a much smaller auxiliary weight instead of rejecting it after one over-regularized run.
- Setup:
  - config `8L x 512`, `MLP_MULT=3`, baseline export
  - `MTP_TOKENS=1`
  - `MTP_WEIGHT=0.1`
  - `50` steps on `fineweb10B_sp1024_localeval`
- Result:
  - artifact `11,132,551`
  - float `val_bpb` `2.830906`
  - roundtrip `val_bpb` `2.831513`
  - roundtrip delta `+0.000608`
- Comparison:
  - `MTP_WEIGHT=0.5`: roundtrip `3.117746`
  - baseline `8L x 512`, `MLP_MULT=3`: roundtrip `2.519009`
- Read:
  - lowering the auxiliary weight helps a lot relative to the first MTP-lite run, but it is still clearly worse than the established baseline.
  - this means the current parameter-free MTP-lite variant is not the kind of candidate that deserves a GPU follow-up yet.
  - the idea is therefore not dead in theory, but this implementation is a reject on the current branch.
- Decision: REJECT the current MTP-lite line; revert the trainer back to baseline

## Late-QAT Smoke Test

- Goal: check whether a minimal late-QAT path is even viable in MLX before spending a longer local run on it.
- Setup:
  - straight-through fake quantization during training only
  - `QAT_MODE=ste`
  - `QAT_BITS=8`
  - `QAT_LAYER_START=7`
  - `QAT_LAYER_END=8`
  - `QAT_TARGET=all`
  - same one-step smoke protocol as earlier runs
- Result:
  - artifact `5,112,820`
  - float `val_bpb` `11.013268`
  - roundtrip `val_bpb` `11.149387`
  - roundtrip delta `+0.136119`
- Baseline smoke comparison:
  - baseline artifact `5,098,731`
  - float `val_bpb` `11.015049`
  - roundtrip `val_bpb` `11.154153`
  - roundtrip delta `+0.139104`
- Read:
  - the late-QAT plumbing works and does not destabilize the trainer immediately.
  - the smoke result is slightly better than baseline, which is enough to justify one real local comparison.
- Decision: REVISE on a real `8L` run before trusting the smoke improvement

## Late-QAT Localeval Probe

- Goal: test whether the late-QAT idea helps the current `8L x 512`, `MLP_MULT=3` leader on a real local protocol instead of only on a one-step smoke check.
- Setup:
  - config `8L x 512`, `MLP_MULT=3`, baseline export
  - `QAT_MODE=ste`
  - `QAT_BITS=8`
  - `QAT_LAYER_START=6`
  - `QAT_LAYER_END=7`
  - `QAT_TARGET=all`
  - `50` steps on `fineweb10B_sp1024_localeval`
- Result:
  - artifact `11,165,000`
  - float `val_bpb` `2.696806`
  - roundtrip `val_bpb` `2.697302`
  - roundtrip delta `+0.000496`
- Baseline comparison on the same local protocol:
  - baseline artifact `9,780,000`
  - float `val_bpb` `2.518481`
  - roundtrip `val_bpb` `2.519009`
  - roundtrip delta `+0.000528`
- Read:
  - this is not competitive on absolute quality, even though the export gap itself is slightly smaller than baseline.
  - so the current late-QAT implementation is learning a more quantization-robust model, but not a better model overall.
  - that is not enough to justify a GPU move yet, because the main metric still loses clearly.
- Decision: REJECT the current late-QAT line; revert the trainer back to baseline

## Shared-Depth Smoke Check

- Goal: test the smallest possible shared-depth / recurrent-depth path after the earlier novelty lines failed, without changing export or optimizer behavior.
- Setup:
  - `NUM_LAYERS=10`
  - `MLP_MULT=3`
  - `SHARED_DEPTH_REUSE=2`
  - intended meaning: last two logical blocks reuse earlier block weights
  - one-step smoke protocol on `fineweb10B_sp1024_smoke`
- Result:
  - artifact `6,962,168`
  - model params `24,140,368`
  - float `val_bpb` `11.030652`
  - roundtrip `val_bpb` `11.224902`
  - roundtrip delta `+0.194250`
- Read:
  - this did not produce the intended parameter sharing.
  - the parameter count and artifact size both increased substantially, which means the current implementation path is not actually tying weights the way the idea requires.
  - so this is not a model-quality reject yet; it is an implementation-path reject. The current naive block reuse approach is not the right way to do shared depth in this trainer.
- Decision: REJECT this implementation path immediately; revert and only revisit shared depth with a real parameter-tying design

## TTT Controls Smoke Check

- Goal: test whether a very small eval-side test-time training path can improve the current `8L x 512`, `MLP_MULT=3` leader without changing training or artifact bytes.
- Setup:
  - export-only evaluation of `logs/localeval_8l_mlp3x_50_mlx_model.npz`
  - `TTT_STEPS=1`
  - `TTT_LR=0.01`
  - `TTT_PARAM_MODE=controls`
  - adaptation happens only during validation, on control tensors plus `skip_weights`
  - `fineweb10B_sp1024_localeval`
- Result:
  - artifact `9,786,156`
  - float `val_bpb` `2.518421`
  - roundtrip `val_bpb` `2.518956`
  - roundtrip delta `+0.000535`
- Baseline comparison on the same checkpoint and dataset:
  - baseline artifact `9,780,415`
  - baseline float `val_bpb` `2.518481`
  - baseline roundtrip `val_bpb` `2.519009`
  - baseline roundtrip delta `+0.000528`
- Read:
  - this is a tiny improvement, but it points in the right direction on both float and roundtrip eval.
  - the artifact increase is only from extra code bytes; the quantized model file is unchanged.
  - this is therefore the first novelty line in a while that is worth a stronger follow-up instead of an immediate rejection.
- Decision: REVISE on a slightly stronger TTT setting before moving to a harder proxy

## TTT Controls Follow-up

- Goal: check whether the first positive TTT signal survives a slightly stronger adaptation setting instead of disappearing immediately.
- Setup:
  - same loaded checkpoint and dataset as the first TTT run
  - `TTT_STEPS=3`
  - `TTT_LR=0.01`
  - `TTT_PARAM_MODE=controls`
- Result:
  - artifact `9,786,156`
  - float `val_bpb` `2.518364`
  - roundtrip `val_bpb` `2.518940`
  - roundtrip delta `+0.000577`
- Comparison:
  - baseline roundtrip `2.519009`
  - `TTT_STEPS=1` roundtrip `2.518956`
- Read:
  - the improvement is still very small, but it remains directionally positive at `3` steps instead of collapsing.
  - `TTT_STEPS=3` is slightly better than `TTT_STEPS=1` on absolute roundtrip `val_bpb`, though it widens the float-to-roundtrip gap a bit.
  - this is strong enough to justify one harder proxy on the best full-shard `8L` checkpoint before deciding whether TTT is real or just a localeval artifact.
- Decision: REVISE on the full-shard `200`-step `8L` checkpoint

## TTT Controls Full-Shard Gate

- Goal: test whether the first promising TTT signal survives the strongest completed local proxy instead of being a `localeval` artifact.
- Setup:
  - export-only evaluation of `logs/fullshard_8l_mlp3x_200_mlx_model.npz`
  - `TTT_STEPS=1`
  - `TTT_LR=0.01`
  - `TTT_PARAM_MODE=controls`
  - `fineweb10B_sp1024`
- Result:
  - artifact `11,163,392`
  - float `val_bpb` `2.086366`
  - roundtrip `val_bpb` `2.088562`
  - roundtrip delta `+0.002196`
- Baseline comparison on the same checkpoint and dataset:
  - baseline artifact `11,157,651`
  - baseline float `val_bpb` `2.071853`
  - baseline roundtrip `val_bpb` `2.073611`
  - baseline roundtrip delta `+0.001758`
- Read:
  - the full-shard gate decisively rejects the current TTT idea.
  - both float and roundtrip quality are much worse than the baseline export-only evaluation, despite the small positive movement on `localeval`.
  - this means the current controls-only TTT path is overfitting to the tiny proxy rather than improving the real local objective.
  - it also took hours to evaluate on MLX, which makes it a poor local loop even if the result had been neutral.
- Decision: REJECT the current TTT line; revert the trainer back to baseline

## Shared-Depth Real-Tying Smoke Check

- Goal: revisit shared depth with a real parameter-tying implementation after the earlier naive block-reuse path proved not to share weights at all.
- Setup:
  - `NUM_LAYERS=10`
  - `MLP_MULT=3`
  - `SHARED_DEPTH_REUSE=2`
  - implementation: `10` logical layers backed by `8` unique blocks, with the last two logical blocks reusing the last two unique blocks
  - one-step smoke protocol on `fineweb10B_sp1024_smoke`
- Result:
  - model params `19,417,664`
  - artifact `5,626,689`
  - float `val_bpb` `11.030408`
  - roundtrip `val_bpb` `11.226376`
  - roundtrip delta `+0.195968`
- Comparison:
  - previous naive shared-depth attempt: `24,140,368` params, artifact `6,962,168`
  - baseline smoke: artifact `5,098,731`, float `11.015049`, roundtrip `11.154153`
- Read:
  - the important implementation problem is fixed: parameter count now matches the intended `8`-block budget instead of inflating.
  - quality is still slightly worse than the plain smoke baseline, but not by enough to reject the line at the implementation stage.
  - this is now a legitimate model candidate rather than a broken plumbing experiment.
- Decision: REVISE on a real `localeval` run

## Shared-Depth Real-Tying Localeval Probe

- Goal: test whether the first real shared-depth model can beat the current `8L x 512`, `MLP_MULT=3` leader once the implementation is fixed.
- Setup:
  - `NUM_LAYERS=10`
  - `MLP_MULT=3`
  - `SHARED_DEPTH_REUSE=2`
  - `50` steps on `fineweb10B_sp1024_localeval`
- Result:
  - artifact `11,196,930`
  - float `val_bpb` `2.696429`
  - roundtrip `val_bpb` `2.696761`
  - roundtrip delta `+0.000331`
- Baseline comparison on the same local protocol:
  - baseline artifact `9,780,415`
  - baseline float `val_bpb` `2.518481`
  - baseline roundtrip `val_bpb` `2.519009`
  - baseline roundtrip delta `+0.000528`
- Read:
  - the real shared-depth implementation works, but this first `10` logical / `8` unique block variant is not competitive.
  - it gives away far too much absolute quality and also increases artifact size, mostly from the larger `skip_weights` tensor and code bytes.
  - the shared-depth family is therefore not validated yet, but the step size here may simply be too aggressive.
- Decision: REVISE once on a milder `9` logical / `8` unique block configuration

## Shared-Depth Mild Follow-up

- Goal: test the smallest nontrivial shared-depth step after the `10/8` variant proved too aggressive.
- Setup:
  - `NUM_LAYERS=9`
  - `MLP_MULT=3`
  - `SHARED_DEPTH_REUSE=1`
  - `50` steps on `fineweb10B_sp1024_localeval`
- Result:
  - artifact `11,197,136`
  - float `val_bpb` `2.682649`
  - roundtrip `val_bpb` `2.683057`
  - roundtrip delta `+0.000408`
- Comparison:
  - `10` logical / `8` unique blocks: roundtrip `2.696761`
  - baseline `8L x 512`, `MLP_MULT=3`: roundtrip `2.519009`
- Read:
  - the milder shared-depth pattern is meaningfully better than the `10/8` variant, so the implementation itself is not broken.
  - but it is still far from the established `8L` baseline on absolute quality, while artifact size remains worse.
  - that is enough to reject the current shared-depth family on this branch.
- Decision: REJECT the current shared-depth line; revert the trainer back to baseline

## MLP-Only Tail Smoke Check

- Goal: test a compression-aware architecture tweak on the current `8L x 512`, `MLP_MULT=3` leader by removing attention only from the last two blocks.
- Setup:
  - `NUM_LAYERS=8`
  - `MLP_MULT=3`
  - `ATTN_DISABLED_LAYER_START=6`
  - one-step smoke protocol on `fineweb10B_sp1024_smoke`
- Result:
  - model params `17,844,272`
  - artifact `5,084,182`
  - float `val_bpb` `11.122025`
  - roundtrip `val_bpb` `11.295300`
  - roundtrip delta `+0.173276`
- Baseline smoke comparison:
  - baseline artifact `5,098,731`
  - baseline float `val_bpb` `11.015049`
  - baseline roundtrip `val_bpb` `11.154153`
  - baseline roundtrip delta `+0.139104`
- Read:
  - this saves real parameters and bytes, but the quality hit is already too large on the cheapest proxy.
  - the family only deserves one milder retry before rejection.
- Decision: REVISE once with only the final attention block removed

## MLP-Only Tail Mild Follow-up

- Goal: check whether removing just the final attention block keeps most of the quality while preserving some of the size reduction.
- Setup:
  - `NUM_LAYERS=8`
  - `MLP_MULT=3`
  - `ATTN_DISABLED_LAYER_START=7`
  - one-step smoke protocol on `fineweb10B_sp1024_smoke`
- Result:
  - model params `18,630,712`
  - artifact `5,353,803`
  - float `val_bpb` `11.198115`
  - roundtrip `val_bpb` `11.359474`
  - roundtrip delta `+0.161359`
- Comparison:
  - `ATTN_DISABLED_LAYER_START=6`: roundtrip `11.295300`
  - baseline smoke: roundtrip `11.154153`
- Read:
  - the one-block version is still clearly worse than the baseline and not even better than the two-block tail on absolute quality.
  - that is enough to reject the current MLP-only tail family before spending a real `localeval` run on it.
- Decision: REJECT the current MLP-only tail line; revert the trainer back to baseline

## KV-Head Reduction Probe

- Goal: test whether reducing KV heads from `4` to `2` gives a useful quality/size tradeoff on the current `8L x 512`, `MLP_MULT=3` leader.
- Setup:
  - `NUM_LAYERS=8`
  - `MODEL_DIM=512`
  - `NUM_HEADS=8`
  - `NUM_KV_HEADS=2`
  - `MLP_MULT=3`
  - `50` steps on `fineweb10B_sp1024_localeval`
- Result:
  - model params `18,368,576`
  - artifact `11,825,451`
  - float `val_bpb` `2.713379`
  - roundtrip `val_bpb` `2.713775`
  - roundtrip delta `+0.000396`
- Baseline comparison on the same local protocol:
  - baseline artifact `9,780,415`
  - baseline float `val_bpb` `2.518481`
  - baseline roundtrip `val_bpb` `2.519009`
  - baseline roundtrip delta `+0.000528`
- Read:
  - raw model quality is not competitive at all, so this architecture variant is already a reject.
  - the unexpectedly large artifact revealed an export-path issue rather than a hidden win: many smaller attention tensors were being kept in float.
- Decision: REVISE once on the export path only, to isolate the quantization issue before rejecting the whole line

## Keep-Float Threshold Export Check

- Goal: test whether lowering the float-passthrough threshold in the exporter fixes the artifact bloat seen on the `NUM_KV_HEADS=2` model.
- Setup:
  - export-only eval of `logs/localeval_8l_mlp3x_kv2_50_mlx_model.npz`
  - `INT8_KEEP_FLOAT_MAX_NUMEL=8192`
  - same `8L x 512`, `NUM_HEADS=8`, `NUM_KV_HEADS=2`, `MLP_MULT=3` config on `fineweb10B_sp1024_localeval`
- Result:
  - artifact `10,539,101`
  - float `val_bpb` `2.719646`
  - roundtrip `val_bpb` `2.720378`
  - roundtrip delta `+0.000731`
- Comparison:
  - original `NUM_KV_HEADS=2` export: artifact `11,825,451`, roundtrip `2.713775`
  - baseline `8L x 512`, `MLP_MULT=3`: artifact `9,780,415`, roundtrip `2.519009`
- Read:
  - lowering `INT8_KEEP_FLOAT_MAX_NUMEL` fixes the export pathology: the artifact drops by about `1.29 MB` because the smaller KV-head attention tensors are quantized instead of stored in float.
  - that exporter knob is useful infrastructure, but it does not rescue the underlying `NUM_KV_HEADS=2` model family.
  - the architecture itself is still far behind the established local leader on quality.
- Decision: REJECT the current `NUM_KV_HEADS=2` line; KEEP the export threshold knob for future compression-aware experiments

## Head Geometry Probe (`4` Heads)

- Goal: test whether the current `8L x 512`, `MLP_MULT=3` leader is using the wrong attention head geometry rather than the wrong depth/MLP balance.
- Setup:
  - `NUM_LAYERS=8`
  - `MODEL_DIM=512`
  - `NUM_HEADS=4`
  - `NUM_KV_HEADS=4`
  - `MLP_MULT=3`
  - `50` steps on `fineweb10B_sp1024_localeval`
- Result:
  - model params `21,514,272`
  - artifact `12,324,105`
  - float `val_bpb` `2.690730`
  - roundtrip `val_bpb` `2.691056`
  - roundtrip delta `+0.000325`
- Baseline comparison on the same local protocol:
  - baseline artifact `9,780,415`
  - baseline roundtrip `2.519009`
- Read:
  - this head geometry is not competitive on quality and it also expands the artifact substantially.
  - it is therefore not a plausible next direction for the current branch.
- Decision: REJECT `NUM_HEADS=4, NUM_KV_HEADS=4`

## Head Geometry Probe (`16/4`)

- Goal: test the opposite head-dimension direction after the `4`-head configuration missed badly.
- Setup:
  - `NUM_LAYERS=8`
  - `MODEL_DIM=512`
  - `NUM_HEADS=16`
  - `NUM_KV_HEADS=4`
  - `MLP_MULT=3`
  - `50` steps on `fineweb10B_sp1024_localeval`
- Result:
  - model params `18,368,640`
  - artifact `11,853,830`
  - float `val_bpb` `2.723723`
  - roundtrip `val_bpb` `2.723552`
  - roundtrip delta `-0.000172`
- Comparison:
  - `NUM_HEADS=4, NUM_KV_HEADS=4`: roundtrip `2.691056`
  - baseline `8L x 512, MLP3`: roundtrip `2.519009`
- Read:
  - the `16/4` geometry is even worse than the `4/4` variant on absolute quality.
  - both simple head-geometry changes are now clearly below the current local frontier.
- Decision: REJECT the current head-geometry line; move back to export-only testing on the established `8L` leader

## Keep-Float Threshold Full-Shard Check

- Goal: test whether the new `INT8_KEEP_FLOAT_MAX_NUMEL` exporter knob helps on the actual best full-shard checkpoint instead of only on the rejected `NUM_KV_HEADS=2` side branch.
- Setup:
  - export-only eval of `logs/fullshard_8l_mlp3x_200_mlx_model.npz`
  - `INT8_KEEP_FLOAT_MAX_NUMEL=8192`
  - same `8L x 512`, `NUM_HEADS=8`, `NUM_KV_HEADS=4`, `MLP_MULT=3` config on `fineweb10B_sp1024`
- Result:
  - artifact `11,160,378`
  - float `val_bpb` `2.090525`
  - roundtrip `val_bpb` `2.092806`
  - roundtrip delta `+0.002281`
- Baseline comparison on the same checkpoint and dataset:
  - baseline artifact `11,157,651`
  - baseline float `val_bpb` `2.071853`
  - baseline roundtrip `val_bpb` `2.073611`
  - baseline roundtrip delta `+0.001758`
- Read:
  - the lower keep-float threshold does not improve the current best checkpoint.
  - on this model it is slightly worse on both bytes and roundtrip quality, so it should not replace the current default export for the leading `8L` family.
  - the knob is still useful infrastructure for future compression-aware experiments, but not a win on the frontier model.
- Decision: REJECT `INT8_KEEP_FLOAT_MAX_NUMEL=8192` as the default export for the current leader

## Width Trim Probe (`dim=480`)

- Goal: test the first direct model-width reduction on the winning `8L x 512`, `MLP_MULT=3` family instead of only trimming MLP hidden size.
- Setup:
  - `NUM_LAYERS=8`
  - `MODEL_DIM=480`
  - `NUM_HEADS=8`
  - `NUM_KV_HEADS=4`
  - `MLP_MULT=3`
  - `50` steps on `fineweb10B_sp1024_localeval`
- Result:
  - model params `17,097,664`
  - artifact `9,947,804`
  - float `val_bpb` `2.689788`
  - roundtrip `val_bpb` `2.690572`
  - roundtrip delta `+0.000785`
- Baseline comparison on the same local protocol:
  - baseline artifact `9,780,415`
  - baseline float `val_bpb` `2.518481`
  - baseline roundtrip `val_bpb` `2.519009`
  - baseline roundtrip delta `+0.000528`
- Read:
  - this is a meaningful size-aware fallback point: it gets the model under `10 MB` on the local export path while preserving a sane export gap.
  - but the absolute quality loss is still too large to challenge the current `8L x 512, MLP3` leader.
  - so the width axis is not dead, but `480` is too aggressive as the first trim.
- Decision: REVISE once on a milder width trim (`dim=496`)

## Width Trim Follow-up (`dim=496`)

- Goal: check whether a much milder width reduction can recover most of the quality while keeping some of the size win from the `dim=480` fallback.
- Setup:
  - `NUM_LAYERS=8`
  - `MODEL_DIM=496`
  - `NUM_HEADS=8`
  - `NUM_KV_HEADS=4`
  - `MLP_MULT=3`
  - `50` steps on `fineweb10B_sp1024_localeval`
- Result:
  - model params `18,238,976`
  - artifact `10,526,297`
  - float `val_bpb` `2.677585`
  - roundtrip `val_bpb` `2.678736`
  - roundtrip delta `+0.001151`
- Comparison:
  - `dim=480`: artifact `9,947,804`, roundtrip `2.690572`
  - baseline `8L x 512, MLP3`: artifact `9,780,415`, roundtrip `2.519009`
- Read:
  - `496` is a better width-trim point than `480`, so the direction itself is coherent.
  - but it still loses too much quality to threaten the current leader, and the export gap is larger than both baseline and `480`.
  - that makes `496` a frontier-adjacent fallback, not a winner.
- Decision: REVISE once more on a final near-baseline width trim (`dim=504`)

## Width Boundary Note (`dim=504`)

- Goal: test the last near-baseline width point after `496`.
- Setup:
  - attempted `MODEL_DIM=504` with `NUM_HEADS=8`
- Result:
  - configuration is invalid in this trainer because `head_dim = 504 / 8 = 63`, and RoPE requires an even head dimension
- Read:
  - the meaningful width boundary for this family is therefore already saturated under the current `8`-head geometry.
- Decision: no result to keep; move to export-only checks on the `dim=496` checkpoint

## `dim=496` FP16-Embed Export Check

- Goal: test whether the best width-trim fallback can recover some post-quant quality by keeping embeddings in `fp16`.
- Setup:
  - export-only eval of `logs/localeval_8l_dim496_mlp3x_50_mlx_model.npz`
  - `TRAIN_SEQ_LEN=256`
  - `QUANT_FP16_EMBED=1`
  - same `8L x 496`, `NUM_HEADS=8`, `NUM_KV_HEADS=4`, `MLP_MULT=3` config on `fineweb10B_sp1024_localeval`
- Result:
  - artifact `10,852,312`
  - float `val_bpb` `2.677585`
  - roundtrip `val_bpb` `2.678405`
  - roundtrip delta `+0.000819`
- Comparison:
  - baseline `dim=496` export: artifact `10,526,297`, roundtrip `2.678736`, delta `+0.001151`
- Read:
  - `fp16_embed` slightly improves roundtrip quality on the `dim=496` fallback, but only by about `0.00033 bpb`.
  - the cost is about `+326 KB`, so this is a real but modest quality/size trade rather than a clear win.
  - that keeps `dim=496` alive as a size-aware fallback family, but still not close enough to the `512` leader to become the new default direction.
- Decision: REVISE once on the complementary export trade, partial `int6`

## `dim=496` Partial-INT6 Export Check

- Goal: test the opposite export trade on the best width-trim fallback, smaller bytes with controlled post-quant degradation.
- Setup:
  - export-only eval of `logs/localeval_8l_dim496_mlp3x_50_mlx_model.npz`
  - `TRAIN_SEQ_LEN=256`
  - `QUANT_INT6_LAYER_START=4`
  - `QUANT_INT6_LAYER_END=5`
  - `QUANT_INT6_TARGET=all`
  - same `8L x 496`, `NUM_HEADS=8`, `NUM_KV_HEADS=4`, `MLP_MULT=3` config on `fineweb10B_sp1024_localeval`
- Result:
  - artifact `9,351,550`
  - float `val_bpb` `2.677585`
  - roundtrip `val_bpb` `2.678837`
  - roundtrip delta `+0.001252`
- Comparison:
  - baseline `dim=496` export: artifact `10,526,297`, roundtrip `2.678736`
  - `dim=496` with `fp16_embed`: artifact `10,852,312`, roundtrip `2.678405`
  - `dim=480` baseline export: artifact `9,947,804`, roundtrip `2.690572`
- Read:
  - this is the strongest size-first point on the width-trim line so far.
  - compared with plain `dim=496`, it saves about `1.17 MB` for only about `+0.00010 bpb` extra roundtrip loss.
  - it is still well behind the main `512` leader on absolute quality, but it is now clearly better than the more aggressive `dim=480` fallback on both size and quality.
- Decision: REVISE on a harder full-shard run of the `dim=496` family

## Matched Full-Shard Width-Trim Gate (`seq_len=256`)

- Goal: test whether the `dim=496` width-trim result survives a harder full-shard protocol once compared against a matched `dim=512` control instead of the older `seq_len=1024` baseline runs.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - `VAL_BATCH_SIZE=65536`
  - seed `1337`
  - compared:
    - `8L x 496`, `NUM_HEADS=8`, `NUM_KV_HEADS=4`, `MLP_MULT=3`
    - matched control `8L x 512`, `NUM_HEADS=8`, `NUM_KV_HEADS=4`, `MLP_MULT=3`
- Results:
  - `8L x 496`, `MLP_MULT=3`:
    - artifact `11,263,219`
    - float `val_bpb` `2.532125`
    - roundtrip `val_bpb` `2.532076`
    - roundtrip delta `-0.000049`
  - matched `8L x 512`, `MLP_MULT=3`:
    - artifact `11,909,972`
    - float `val_bpb` `2.533586`
    - roundtrip `val_bpb` `2.534429`
    - roundtrip delta `+0.000843`
- Read:
  - on this matched full-shard `seq_len=256` protocol, `dim=496` beats the `dim=512` control on both artifact size and roundtrip quality.
  - the win is small in quality terms, but it is directionally important because it turns the width-trim line from a pure fallback into a real frontier candidate.
  - the comparison is only one seed so far, so the right next move is confirmation, not promotion to default.
- Decision: KEEP and confirm with a second-seed full-shard `dim=496` run on the same protocol

## Matched Full-Shard Width-Trim Confirmation (`dim=496`, seed `2024`)

- Goal: check whether the `dim=496` improvement on the matched `seq_len=256` full-shard protocol survives a second seed before running the missing paired `dim=512` control.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - `VAL_BATCH_SIZE=65536`
  - seed `2024`
  - `8L x 496`, `NUM_HEADS=8`, `NUM_KV_HEADS=4`, `MLP_MULT=3`
- Result:
  - artifact `11,272,719`
  - float `val_bpb` `2.527553`
  - roundtrip `val_bpb` `2.528927`
  - roundtrip delta `+0.001374`
- Comparison:
  - seed `1337` `dim=496`: artifact `11,263,219`, roundtrip `2.532076`
- Read:
  - `dim=496` remains stable on the second seed and is slightly better than its own first-seed roundtrip result.
  - this is enough to keep the width-trim family active, but not enough to declare it the new default because the matched `dim=512` seed `2024` control is still missing.
  - the right next step is now explicit: run the paired `dim=512`, seed `2024`, `seq_len=256` control and then decide the frontier on averages instead of single points.
- Decision: KEEP; run the missing paired `dim=512` seed `2024` control next

## Matched Full-Shard Width-Trim Frontier (`dim=496` vs `dim=512`, two seeds)

- Goal: settle the width-trim line on a fully matched two-seed full-shard protocol before moving to export-only refinement.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - `VAL_BATCH_SIZE=65536`
  - seeds `1337` and `2024`
  - compared:
    - `8L x 496`, `NUM_HEADS=8`, `NUM_KV_HEADS=4`, `MLP_MULT=3`
    - `8L x 512`, `NUM_HEADS=8`, `NUM_KV_HEADS=4`, `MLP_MULT=3`
- Seed `2024` matched control:
  - `8L x 512`, `MLP_MULT=3`:
    - artifact `11,917,239`
    - float `val_bpb` `2.534723`
    - roundtrip `val_bpb` `2.535625`
    - roundtrip delta `+0.000902`
- Two-seed averages:
  - `8L x 496`, `MLP_MULT=3`:
    - mean artifact `11,267,969`
    - mean float `val_bpb` `2.529839`
    - mean roundtrip `val_bpb` `2.530502`
    - mean roundtrip delta `+0.000663`
  - `8L x 512`, `MLP_MULT=3`:
    - mean artifact `11,913,606`
    - mean float `val_bpb` `2.534154`
    - mean roundtrip `val_bpb` `2.535027`
    - mean roundtrip delta `+0.000873`
- Read:
  - the width-trim improvement is now real on this protocol: `dim=496` wins on both bytes and quality across two matched seeds.
  - the gain is still modest in absolute quality terms, so this does not erase the older longer-schedule `dim=512` evidence; it establishes `dim=496` as the best current candidate on the specific full-shard `seq_len=256`, `100`-step proxy.
  - the correct next move is not more width-search. It is export refinement on the winning `dim=496` family, starting with the previously promising `q45` partial-int6 setting.
- Decision: KEEP; promote `dim=496` to the current leader on the matched `seq_len=256` proxy and move to export-only refinement

## `dim=496` Matched-Proxy Export Refinement (`q45`)

- Goal: test whether the earlier promising partial-int6 export (`layers 4..5`, `target=all`) still gives a good size/quality trade on the stronger `dim=496` matched-proxy leader.
- Setup:
  - export-only eval of `logs/fullshard_8l_dim496_mlp3x_100_seed2024_seq256_mlx_model.npz`
  - `TRAIN_SEQ_LEN=256`
  - `QUANT_INT6_LAYER_START=4`
  - `QUANT_INT6_LAYER_END=5`
  - `QUANT_INT6_TARGET=all`
  - same `8L x 496`, `NUM_HEADS=8`, `NUM_KV_HEADS=4`, `MLP_MULT=3` config on `fineweb10B_sp1024`
- Result:
  - artifact `10,122,724`
  - float `val_bpb` `2.527553`
  - roundtrip `val_bpb` `2.528980`
  - roundtrip delta `+0.001427`
- Comparison:
  - baseline export on the same checkpoint: artifact `11,272,719`, roundtrip `2.528927`, delta `+0.001374`
- Read:
  - `q45` keeps quality effectively flat on this checkpoint while saving about `1.15 MB`.
  - the tiny roundtrip loss (`~0.00005 bpb`) is well within the range that makes this a serious keep candidate rather than a curiosity.
  - this is strong enough to justify one confirmation on the other matched-seed checkpoint, but not more export tuning than that.
- Decision: KEEP; confirm `q45` on the other `dim=496` matched-proxy checkpoint, then stop export micro-tuning

## Novel Architecture Check — `LN_SCALE`

- Source check before run:
  - latest commit on `mlx/8l-mlp3-ttt-20260324-2348-opus46` is still `28d7882`, which reports that the full feature bundle's quality survives quantization.
  - from that branch, `LN_SCALE` was the cheapest standalone architecture-side transfer to test first.
- Goal: test whether `LN_SCALE` alone helps the current `8L x 496`, `MLP3` family, without pulling in the heavier feature bundle.
- Smoke setup:
  - dataset `fineweb10B_sp1024_smoke`
  - `ITERATIONS=5`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - `LN_SCALE=1`
- Smoke result:
  - artifact `5,710,819`
  - float `val_bpb` `5.143443`
  - roundtrip `val_bpb` `5.312119`
  - roundtrip delta `+0.168676`
- Real probe setup:
  - dataset `fineweb10B_sp1024_localeval`
  - `ITERATIONS=50`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - `LN_SCALE=1`
  - model `8L x 496`, `NUM_HEADS=8`, `NUM_KV_HEADS=4`, `MLP_MULT=3`
- Real probe result:
  - artifact `10,483,163`
  - float `val_bpb` `2.704834`
  - roundtrip `val_bpb` `2.705922`
  - roundtrip delta `+0.001088`
- Comparison:
  - baseline `localeval_8l_dim496_mlp3x_50`: artifact `10,526,297`, roundtrip `2.678736`
- Read:
  - `LN_SCALE` is not a subtle miss here; it is clearly worse than the current `dim=496` baseline on the first real local check.
  - so this cheap novelty path does not earn a longer run in the current environment.
- Decision: REJECT and revert the code path

## Novel Architecture Check — Partial RoPE (`ROPE_DIMS=16`)

- Source check before run:
  - latest commit on `mlx/8l-mlp3-ttt-20260324-2348-opus46` is still `28d7882`.
  - after `LN_SCALE` failed, the next cheapest architecture-side transfer from that branch was cached partial RoPE.
- Goal: test whether reducing rotary application to the first `16` attention dims helps the current `8L x 496`, `MLP3` family.
- Smoke setup:
  - dataset `fineweb10B_sp1024_smoke`
  - `ITERATIONS=5`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - `ROPE_DIMS=16`
- Smoke result:
  - artifact `6,781,321`
  - float `val_bpb` `4.133306`
  - roundtrip `val_bpb` `4.141989`
  - roundtrip delta `+0.008683`
- Real probe setup:
  - dataset `fineweb10B_sp1024_localeval`
  - `ITERATIONS=50`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - `ROPE_DIMS=16`
  - model `8L x 496`, `NUM_HEADS=8`, `NUM_KV_HEADS=4`, `MLP_MULT=3`
- Real probe result:
  - artifact `10,615,771`
  - float `val_bpb` `2.740106`
  - roundtrip `val_bpb` `2.740652`
  - roundtrip delta `+0.000547`
- Comparison:
  - baseline `localeval_8l_dim496_mlp3x_50`: artifact `10,526,297`, roundtrip `2.678736`
- Read:
  - partial RoPE is also a clear miss on the first real check; the gap versus baseline is too large to justify a longer run.
  - this means the cheap single-feature transfers from the other branch are not carrying over cleanly.
- Decision: REJECT and revert the code path

## Novel Architecture Check — Lexical Bundle (`SmearGate + BigramHash`)

- Source check before run:
  - latest commit on `mlx/8l-mlp3-ttt-20260324-2348-opus46` remained `28d7882`.
  - after cheap single-feature transfers failed, the next coherent novelty step was a lightweight lexical bundle rather than another isolated knob.
- Goal: test whether `SmearGate + BigramHash` helps the current `8L x 496`, `MLP3` family.
- Smoke setup:
  - dataset `fineweb10B_sp1024_smoke`
  - `ITERATIONS=5`
  - `BIGRAM_VOCAB_SIZE=2048`
  - `BIGRAM_DIM=128`
  - `SMEAR_ENABLED=1`
- Smoke result:
  - artifact `5,900,418`
  - float `val_bpb` `4.245186`
  - roundtrip `val_bpb` `4.264040`
  - roundtrip delta `+0.018854`
- Real probe setup:
  - dataset `fineweb10B_sp1024_localeval`
  - `ITERATIONS=50`
  - same lexical-bundle config on `8L x 496`, `NUM_HEADS=8`, `NUM_KV_HEADS=4`, `MLP_MULT=3`
- Real probe result:
  - artifact `10,422,456`
  - float `val_bpb` `2.707991`
  - roundtrip `val_bpb` `2.708264`
  - roundtrip delta `+0.000273`
- Comparison:
  - baseline `localeval_8l_dim496_mlp3x_50`: artifact `10,526,297`, roundtrip `2.678736`
- Read:
  - the lexical bundle is slightly smaller, but it loses far too much quality to be competitive.
  - that makes it a reject in the current local environment, even before adding more of the feature stack.
- Decision: REJECT and revert the code path

## Novel Architecture Check — Lexical Bundle + ValueEmbedding (`VE_LAYERS=6,7`)

- Goal: test whether adding `ValueEmbedding` to the lexical bundle recovers the quality loss and gets closer to the stronger full-feature branch.
- Smoke setup:
  - dataset `fineweb10B_sp1024_smoke`
  - `ITERATIONS=5`
  - `BIGRAM_VOCAB_SIZE=2048`
  - `BIGRAM_DIM=128`
  - `SMEAR_ENABLED=1`
  - `VE_ENABLED=1`
  - `VE_DIM=128`
  - `VE_LAYERS=6,7`
- Smoke result:
  - float `val_bpb` `4.594386`
  - serialization initially crashed with `std::bad_cast`
  - root cause: non-array entries in `model.state` were being passed to `mx.savez`
- Read:
  - even before fixing serialization, the float smoke result was clearly worse than both the plain lexical bundle and the baseline family.
  - the serialization bug is useful infrastructure to fix, but it does not rescue the architecture idea itself.
- Decision: REJECT from smoke; keep only the serialization fix

## Novel Architecture Check — `XSA_LAST_N=2`

- Goal: test `XSA` as a more distinct architecture-side transfer from the other branch, without mixing in the lexical bundle.
- Smoke setup:
  - dataset `fineweb10B_sp1024_smoke`
  - `ITERATIONS=5`
  - `XSA_LAST_N=2`
  - baseline `8L x 496`, `MLP3` otherwise unchanged
- Smoke result:
  - artifact `6,365,693`
  - float `val_bpb` `4.156257`
  - roundtrip `val_bpb` `4.210553`
  - roundtrip delta `+0.054296`
- Read:
  - `XSA` does not need a real `localeval` run here; the smoke roundtrip degradation is already too large for a keep decision.
  - this is another reject, and it reinforces that the strong result on the other branch is likely coming from interactions in the full bundle rather than any single transferred feature.
- Decision: REJECT and revert the code path

## Integrated Architecture Check — Full Feature Bundle (temporary runner from `mlx/8l-mlp3-ttt-20260324-2348-opus46`)

- Source check before run:
  - latest commit on `mlx/8l-mlp3-ttt-20260324-2348-opus46` remained `28d7882`.
  - instead of re-porting the whole branch into this one, I ran that branch's trainer directly as a temporary script to test the integrated architecture on the current protocol.
- Config tested:
  - `8L x 496`, `MLP3`
  - `BIGRAM_VOCAB_SIZE=2048`
  - `XSA_LAST_N=4`
  - `ROPE_DIMS=16`
  - `LN_SCALE=1`
  - `VE_ENABLED=1`
  - `VE_DIM=128`
  - `VE_LAYERS=6,7` (best-effort guess; exact value was not recorded in that branch log)
  - `EMA_ENABLED=0`
  - `LATE_QAT_THRESHOLD=0`
- Smoke result:
  - artifact `6,357,440`
  - float `val_bpb` `4.367815`
  - roundtrip `val_bpb` `4.368111`
  - roundtrip delta `+0.000297`
- Real probe result:
  - runner: temporary script from branch `mlx/8l-mlp3-ttt-20260324-2348-opus46`
  - dataset `fineweb10B_sp1024_localeval`
  - `ITERATIONS=50`
  - artifact `10,544,586`
  - float `val_bpb` `2.734394`
  - roundtrip `val_bpb` `2.734719`
  - roundtrip delta `+0.000325`
- Comparison:
  - current `localeval` `8L x 496`, `MLP3` baseline: artifact `10,526,297`, roundtrip `2.678736`
- Read:
  - the integrated bundle from the other branch does not transfer cleanly to this short local protocol as configured here.
  - however, unlike the one-knob transfers, this is still the most credible candidate for a longer-schedule check, because the source branch's positive result came from a much longer run.
- Decision: REVISE on a harder full-shard run before killing the architecture family

## Integrated Architecture Check — Full Feature Bundle, Harder Full-Shard Run

- Goal: test whether the integrated bundle only looked bad because the short `localeval` proxy was undertraining it.
- Setup:
  - runner: temporary script from branch `mlx/8l-mlp3-ttt-20260324-2348-opus46`
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - same integrated bundle config:
    - `BIGRAM_VOCAB_SIZE=2048`
    - `XSA_LAST_N=4`
    - `ROPE_DIMS=16`
    - `LN_SCALE=1`
    - `VE_ENABLED=1`
    - `VE_DIM=128`
    - `VE_LAYERS=6,7`
    - `EMA_ENABLED=0`
    - `LATE_QAT_THRESHOLD=0`
- Result:
  - artifact `11,295,862`
  - float `val_bpb` `2.567206`
  - roundtrip `val_bpb` `2.567260`
  - roundtrip delta `+0.000053`
- Comparison:
  - current matched-proxy `8L x 496`, `MLP3` baseline seed `1337`: artifact `11,263,219`, roundtrip `2.532076`
  - current matched-proxy `8L x 496`, `MLP3` baseline seed `2024`: artifact `11,272,719`, roundtrip `2.528927`
- Read:
  - even on the harder full-shard protocol, the integrated bundle still loses clearly on quality while also being slightly larger.
  - that is enough to kill this architecture family in the current environment, despite the stronger claim on the other branch.
- Decision: REJECT for the current MLX loop; do not port this bundle further from this branch state

## Activation Check — `leaky_relu^2` on `8L x 496, MLP3`

- Goal: test a minimal block-level activation change that should transfer cleanly to H100 if it helps.
- Setup:
  - added `MLP_ACTIVATION=leakyrelu2` to switch the MLP nonlinearity from baseline `relu^2`
  - smoke: `fineweb10B_sp1024_smoke`, `ITERATIONS=1`
  - real gate: `fineweb10B_sp1024_localeval`, `ITERATIONS=50`, `TRAIN_BATCH_TOKENS=8192`, `TRAIN_SEQ_LEN=256`
  - architecture otherwise unchanged:
    - `NUM_LAYERS=8`
    - `MODEL_DIM=496`
    - `NUM_HEADS=8`
    - `NUM_KV_HEADS=4`
    - `MLP_MULT=3`
- Smoke result:
  - artifact `5,364,911`
  - float `val_bpb` `10.973229`
  - roundtrip `val_bpb` `11.142372`
  - roundtrip delta `+0.169143`
  - this is slightly better than the earlier `dim=496` smoke baseline, so it passed the smoke gate.
- `localeval` result:
  - artifact `10,572,103`
  - float `val_bpb` `2.687110`
  - roundtrip `val_bpb` `2.687900`
  - roundtrip delta `+0.000790`
- Comparison:
  - current `localeval` `8L x 496`, `MLP3` baseline: artifact `10,526,297`, roundtrip `2.678736`
- Read:
  - the small smoke improvement did not carry to the real local gate.
  - this activation change is slightly slower and clearly worse on the metric that matters.
- Decision: REJECT and revert the code path

## Loader Check — `coprime_stride` on `8L x 496, MLP3`

- Goal: test a deterministic training-sample reordering scheme that reduces short-run sample correlation without changing the model or optimizer.
- Setup:
  - added `TRAIN_LOADER_MODE=coprime_stride`
  - loader preloads the train tokens and walks starting offsets with a stride chosen to be coprime with the number of valid sequence starts
  - smoke: `fineweb10B_sp1024_smoke`, `ITERATIONS=1`
  - real gate: `fineweb10B_sp1024_localeval`, `ITERATIONS=50`, `TRAIN_BATCH_TOKENS=8192`, `TRAIN_SEQ_LEN=256`
  - architecture otherwise unchanged:
    - `NUM_LAYERS=8`
    - `MODEL_DIM=496`
    - `NUM_HEADS=8`
    - `NUM_KV_HEADS=4`
    - `MLP_MULT=3`
- Smoke result:
  - artifact `5,372,122`
  - float `val_bpb` `10.791481`
  - roundtrip `val_bpb` `10.970466`
  - roundtrip delta `+0.178985`
- `localeval` result:
  - artifact `10,551,085`
  - float `val_bpb` `2.581955`
  - roundtrip `val_bpb` `2.581892`
  - roundtrip delta `-0.000063`
- Comparison:
  - current `localeval` `8L x 496`, `MLP3` baseline: artifact `10,526,297`, roundtrip `2.678736`
- Read:
  - this is a real improvement, not smoke noise.
  - the gain is large enough to justify a harder proxy immediately.
  - because the model and optimizer are unchanged, this is also one of the cleaner MLX-to-H100 transfer candidates on the branch.
- Decision: KEEP and promote to harder full-shard validation

## Loader Check — `coprime_stride` on `8L x 496, MLP3`, Full-Shard

- Goal: confirm that the coprime-stride gain survives the harder full-shard `100`-step proxy instead of only helping on `localeval`.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - `TRAIN_LOADER_MODE=coprime_stride`
  - architecture otherwise unchanged:
    - `NUM_LAYERS=8`
    - `MODEL_DIM=496`
    - `NUM_HEADS=8`
    - `NUM_KV_HEADS=4`
    - `MLP_MULT=3`
- Result:
  - artifact `11,256,564`
  - float `val_bpb` `2.381523`
  - roundtrip `val_bpb` `2.381618`
  - roundtrip delta `+0.000095`
- Comparison:
  - current matched-proxy `8L x 496`, `MLP3` baseline seed `1337`: artifact `11,263,219`, roundtrip `2.532076`
  - current matched-proxy `8L x 496`, `MLP3` baseline seed `2024`: artifact `11,272,719`, roundtrip `2.528927`
- Read:
  - the improvement survives the harder proxy and is much larger than noise.
  - this is the strongest training-path gain on the branch in quite a while.
  - because the architecture and optimizer are unchanged, this is one of the best current candidates for later H100 confirmation.
- Decision: KEEP and run the seed `2024` full-shard confirmation next

## Loader Check — `coprime_stride` on `8L x 496, MLP3`, Full-Shard Seed Confirmation

- Goal: verify that the harder-proxy `coprime_stride` gain survives a second seed before recommending GPU follow-up.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - `SEED=2024`
  - `TRAIN_LOADER_MODE=coprime_stride`
  - architecture otherwise unchanged:
    - `NUM_LAYERS=8`
    - `MODEL_DIM=496`
    - `NUM_HEADS=8`
    - `NUM_KV_HEADS=4`
    - `MLP_MULT=3`
- Result:
  - artifact `11,265,584`
  - float `val_bpb` `2.383107`
  - roundtrip `val_bpb` `2.384133`
  - roundtrip delta `+0.001026`
- Comparison:
  - current matched-proxy `8L x 496`, `MLP3` baseline seed `2024`: artifact `11,272,719`, roundtrip `2.528927`
  - previous `coprime_stride` seed `1337`: artifact `11,256,564`, roundtrip `2.381618`
- Read:
  - the gain survives the second seed with essentially unchanged artifact size.
  - two-seed mean for `coprime_stride`: artifact `11,261,074`, roundtrip `2.382876`
  - that is far ahead of the earlier matched-proxy `dim=496` baseline mean: artifact `11,267,969`, roundtrip `2.530502`
  - this is now strong enough to justify a later `1xH100` follow-up once we finish the cheapest MLX-side stacking checks.
- Decision: KEEP; treat `coprime_stride` as the current top transferable training-path gain and test export stacking next

## Export Stack Check — `coprime_stride` + `q45`, Full-Shard Seed `2024`

- Goal: test whether the previously useful `q45` export still stacks cleanly on top of the confirmed `coprime_stride` training-path gain.
- Setup:
  - export-only eval of `logs/fullshard_8l_dim496_mlp3x_coprime_100_seed2024_mlx_model.npz`
  - dataset `fineweb10B_sp1024`
  - `QUANT_INT6_LAYER_START=4`
  - `QUANT_INT6_LAYER_END=5`
  - `QUANT_INT6_TARGET=all`
- Result:
  - artifact `10,116,696`
  - float `val_bpb` `2.383107`
  - roundtrip `val_bpb` `2.384196`
  - roundtrip delta `+0.001089`
- Comparison:
  - same `coprime_stride` checkpoint with baseline export: artifact `11,265,584`, roundtrip `2.384133`
- Read:
  - `q45` still stacks cleanly here.
  - it saves about `1.15 MB` with effectively no extra quality loss on top of the already-confirmed training-path gain.
- Decision: KEEP on this checkpoint; confirm on the other `coprime_stride` seed before promoting the combined pairing

## Export Stack Check — `coprime_stride` + `q45`, Full-Shard Seed `1337`

- Goal: confirm that the `q45` export stack also holds on the other confirmed `coprime_stride` checkpoint.
- Setup:
  - export-only eval of `logs/fullshard_8l_dim496_mlp3x_coprime_100_mlx_model.npz`
  - dataset `fineweb10B_sp1024`
  - `QUANT_INT6_LAYER_START=4`
  - `QUANT_INT6_LAYER_END=5`
  - `QUANT_INT6_TARGET=all`
- Result:
  - artifact `10,107,941`
  - float `val_bpb` `2.381523`
  - roundtrip `val_bpb` `2.381657`
  - roundtrip delta `+0.000134`
- Comparison:
  - same `coprime_stride` checkpoint with baseline export: artifact `11,256,564`, roundtrip `2.381618`
- Read:
  - the `q45` stack also holds on the second confirmed checkpoint.
  - two-seed mean for `coprime_stride + q45`: artifact `10,112,318`, roundtrip `2.382927`
  - compared with baseline export on the same `coprime_stride` checkpoints, that is about `1.15 MB` smaller with only about `+0.000051` mean roundtrip `val_bpb` cost.
- Decision: KEEP and promote `coprime_stride + q45` as the current best local pairing; next check should test whether the loader gain generalizes to the nearby `dim=512` family

## Transfer Check — `coprime_stride` on `8L x 512, MLP3`

- Goal: test whether the loader gain generalizes beyond the `dim=496` winner to the nearby higher-width architecture family.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - `TRAIN_LOADER_MODE=coprime_stride`
  - architecture:
    - `NUM_LAYERS=8`
    - `MODEL_DIM=512`
    - `NUM_HEADS=8`
    - `NUM_KV_HEADS=4`
    - `MLP_MULT=3`
- Result:
  - artifact `11,897,883`
  - float `val_bpb` `2.384830`
  - roundtrip `val_bpb` `2.385349`
  - roundtrip delta `+0.000519`
- Comparison:
  - matched-proxy `8L x 512`, `MLP3` baseline: artifact `11,909,972`, roundtrip `2.534429`
- Read:
  - the loader gain clearly generalizes to the nearby `dim=512` family.
  - this is strong evidence that `coprime_stride` is a transferable training-path improvement rather than just a lucky local fit to `dim=496`.
- Decision: KEEP; stack `q45` on this checkpoint next

## Export Stack Check — `dim=512` `coprime_stride` + `q45`

- Goal: test whether the same `q45` export stack also generalizes when the loader gain is applied to the nearby `dim=512` family.
- Setup:
  - export-only eval of `logs/fullshard_8l_dim512_mlp3x_coprime_100_seq256_mlx_model.npz`
  - dataset `fineweb10B_sp1024`
  - `QUANT_INT6_LAYER_START=4`
  - `QUANT_INT6_LAYER_END=5`
  - `QUANT_INT6_TARGET=all`
- Result:
  - artifact `10,669,518`
  - float `val_bpb` `2.384830`
  - roundtrip `val_bpb` `2.385395`
  - roundtrip delta `+0.000565`
- Comparison:
  - same `dim=512 + coprime_stride` checkpoint with baseline export: artifact `11,897,883`, roundtrip `2.385349`
- Read:
  - the export stack also generalizes to the nearby wider family.
  - it saves about `1.23 MB` with effectively no meaningful quality loss.
  - this is now consistent with the `dim=496` result: the main transferable finding is the training-path change, and `q45` remains a clean size-saving add-on.
- Decision: KEEP; finish one last seed-level transfer check on `dim=512` and then stop using MLX for proof-of-transfer

## Transfer Check — `coprime_stride` on `8L x 512, MLP3`, Seed `2024`

- Goal: confirm that the `dim=512` transfer result survives a second seed before stopping MLX-side proof work.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - `SEED=2024`
  - `TRAIN_LOADER_MODE=coprime_stride`
  - architecture:
    - `NUM_LAYERS=8`
    - `MODEL_DIM=512`
    - `NUM_HEADS=8`
    - `NUM_KV_HEADS=4`
    - `MLP_MULT=3`
- Result:
  - artifact `11,909,281`
  - float `val_bpb` `2.384465`
  - roundtrip `val_bpb` `2.385414`
  - roundtrip delta `+0.000949`
- Comparison:
  - matched-proxy `8L x 512`, `MLP3` baseline seed `2024`: artifact `11,917,239`, roundtrip `2.535625`
  - previous `dim=512 + coprime_stride` seed `1337`: artifact `11,897,883`, roundtrip `2.385349`
- Read:
  - the loader gain survives the second seed on the wider family too.
  - two-seed mean for `dim=512 + coprime_stride`: artifact `11,903,582`, roundtrip `2.385381`
  - that is far ahead of the earlier matched `dim=512` baseline mean: artifact `11,913,606`, roundtrip `2.535027`
  - MLX-side proof-of-transfer is now basically saturated for this idea.
- Decision: KEEP; finish the symmetric `q45` stack on this seed and then treat `1xH100` as the next real validation step

## Export Stack Check — `dim=512` `coprime_stride` + `q45`, Seed `2024`

- Goal: finish the symmetric `q45` stack check on the second confirmed `dim=512 + coprime_stride` checkpoint.
- Setup:
  - export-only eval of `logs/fullshard_8l_dim512_mlp3x_coprime_100_seed2024_seq256_mlx_model.npz`
  - dataset `fineweb10B_sp1024`
  - `QUANT_INT6_LAYER_START=4`
  - `QUANT_INT6_LAYER_END=5`
  - `QUANT_INT6_TARGET=all`
- Result:
  - artifact `10,679,345`
  - float `val_bpb` `2.384465`
  - roundtrip `val_bpb` `2.385437`
  - roundtrip delta `+0.000973`
- Comparison:
  - same `dim=512 + coprime_stride` checkpoint with baseline export: artifact `11,909,281`, roundtrip `2.385414`
  - previous `dim=512 + coprime_stride + q45` seed `1337`: artifact `10,669,518`, roundtrip `2.385395`
- Read:
  - the export stack is now symmetric across both `dim=512` seeds too.
  - two-seed mean for `dim=512 + coprime_stride + q45`: artifact `10,674,431`, roundtrip `2.385416`
  - compared with baseline export on the same `dim=512 + coprime_stride` checkpoints, that is about `1.23 MB` smaller with essentially no quality change.
- Decision: KEEP; MLX has now done enough proof work for this idea, so the next local step should return to a new architecture-side method rather than more transfer confirmation

## Norm Check — Peri-LN Style Output Norms on `8L x 496, MLP3 + coprime_stride`

- Goal: test a minimal Peri-LN-style norm placement change after the now-confirmed `coprime_stride` results.
- Setup:
  - added `NORM_STRATEGY=peri` as a toggle
  - implementation: keep existing input RMSNorms and add RMSNorm on each sublayer output before residual addition
  - smoke: `fineweb10B_sp1024_smoke`, `ITERATIONS=1`
  - real gate: `fineweb10B_sp1024_localeval`, `ITERATIONS=50`, `TRAIN_BATCH_TOKENS=8192`, `TRAIN_SEQ_LEN=256`
  - architecture otherwise unchanged:
    - `NUM_LAYERS=8`
    - `MODEL_DIM=496`
    - `NUM_HEADS=8`
    - `NUM_KV_HEADS=4`
    - `MLP_MULT=3`
    - `TRAIN_LOADER_MODE=coprime_stride`
- Smoke result:
  - artifact `5,372,731`
  - float `val_bpb` `4.923381`
  - roundtrip `val_bpb` `6.307974`
  - roundtrip delta `+1.384593`
  - smoke was much better in absolute terms than baseline, so it passed.
- `localeval` result:
  - artifact `11,472,307`
  - float `val_bpb` `2.662285`
  - roundtrip `val_bpb` `2.662914`
  - roundtrip delta `+0.000629`
- Comparison:
  - current `localeval` `8L x 496`, `MLP3`, `coprime_stride` baseline: artifact `10,551,085`, roundtrip `2.581892`
- Read:
  - the smoke win did not survive the real gate.
  - this implementation is slower, larger, and clearly worse on the metric that matters here.
- Decision: REJECT and revert the code path

## Activation Check — xIELU on `8L x 496, MLP3 + coprime_stride`

- Goal: test the paper-backed xIELU activation as a drop-in `ReLU^2` replacement on the current leading family.
- Setup:
  - added `MLP_ACTIVATION=xielu`
  - implementation follows the paper's Appendix A.3 shape with two trainable scalars per layer and default init:
    - `XIELU_BETA=0.5`
    - `XIELU_ALPHA_P_INIT=0.8`
    - `XIELU_ALPHA_N_INIT=0.8`
  - smoke: `fineweb10B_sp1024_smoke`, `ITERATIONS=1`
  - real gate: `fineweb10B_sp1024_localeval`, `ITERATIONS=50`, `TRAIN_BATCH_TOKENS=8192`, `TRAIN_SEQ_LEN=256`
  - architecture otherwise unchanged:
    - `NUM_LAYERS=8`
    - `MODEL_DIM=496`
    - `NUM_HEADS=8`
    - `NUM_KV_HEADS=4`
    - `MLP_MULT=3`
    - `TRAIN_LOADER_MODE=coprime_stride`
- Smoke result:
  - artifact `5,374,772`
  - float `val_bpb` `10.718552`
  - roundtrip `val_bpb` `10.971843`
  - roundtrip delta `+0.253291`
  - smoke was roughly tied with baseline, so it deserved one real local gate.
- `localeval` result:
  - artifact `10,630,241`
  - float `val_bpb` `2.568233`
  - roundtrip `val_bpb` `2.569307`
  - roundtrip delta `+0.001075`
- Comparison:
  - current `localeval` `8L x 496`, `MLP3`, `coprime_stride` baseline: artifact `10,551,085`, roundtrip `2.581892`
- Read:
  - xIELU is a real improvement on the current local gate, not just paper prior.
  - the gain is modest but meaningful, and the artifact increase is tiny relative to the quality improvement.
- Decision: KEEP and promote to harder full-shard validation

## Activation Check — xIELU on `8L x 496, MLP3 + coprime_stride`, Full-Shard

- Goal: test whether xIELU still improves the current `coprime_stride` leader on the harder full-shard `100`-step proxy.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - `MLP_ACTIVATION=xielu`
  - architecture otherwise unchanged:
    - `NUM_LAYERS=8`
    - `MODEL_DIM=496`
    - `NUM_HEADS=8`
    - `NUM_KV_HEADS=4`
    - `MLP_MULT=3`
    - `TRAIN_LOADER_MODE=coprime_stride`
- Result:
  - artifact `11,369,120`
  - float `val_bpb` `2.372964`
  - roundtrip `val_bpb` `2.374201`
  - roundtrip delta `+0.001237`
- Comparison:
  - current `full-shard` `8L x 496`, `MLP3`, `coprime_stride` baseline seed `1337`: artifact `11,256,564`, roundtrip `2.381618`
- Read:
  - xIELU survives the harder proxy and improves absolute quality further.
  - the artifact increase is real but still modest relative to the quality gain.
  - this is now the best architecture-side change on top of the transferable loader improvement.
- Decision: KEEP and stack the best export path next

## Export Stack Check — xIELU + `coprime_stride` + `q45`

- Goal: test whether the best current export path still stacks cleanly on the new best architecture/training combination.
- Setup:
  - export-only eval of `logs/fullshard_8l_dim496_mlp3x_coprime_xielu_100_mlx_model.npz`
  - dataset `fineweb10B_sp1024`
  - `QUANT_INT6_LAYER_START=4`
  - `QUANT_INT6_LAYER_END=5`
  - `QUANT_INT6_TARGET=all`
- Result:
  - artifact `10,227,014`
  - float `val_bpb` `2.372964`
  - roundtrip `val_bpb` `2.374174`
  - roundtrip delta `+0.001210`
- Comparison:
  - same `xIELU + coprime_stride` checkpoint with baseline export: artifact `11,369,120`, roundtrip `2.374201`
- Read:
  - `q45` still stacks cleanly on top of the new best architecture/training combination.
  - it saves about `1.14 MB` while staying effectively tied on roundtrip quality.
  - this is now the strongest complete MLX pairing on the branch.
- Decision: KEEP; stop spending MLX time on more proof and treat `1xH100` as the next validation step

## Activation Check — xIELU on `8L x 496, MLP3 + coprime_stride`, Seed `2024`

- Goal: confirm that the xIELU gain on the harder full-shard proxy survives a second seed before handing off to GPU validation.
- Setup:
  - dataset `fineweb10B_sp1024`
  - `ITERATIONS=100`
  - `TRAIN_BATCH_TOKENS=8192`
  - `TRAIN_SEQ_LEN=256`
  - `SEED=2024`
  - `MLP_ACTIVATION=xielu`
  - architecture otherwise unchanged:
    - `NUM_LAYERS=8`
    - `MODEL_DIM=496`
    - `NUM_HEADS=8`
    - `NUM_KV_HEADS=4`
    - `MLP_MULT=3`
    - `TRAIN_LOADER_MODE=coprime_stride`
- Result:
  - artifact `11,363,970`
  - float `val_bpb` `2.377860`
  - roundtrip `val_bpb` `2.378924`
  - roundtrip delta `+0.001064`
- Comparison:
  - previous xIELU seed `1337`: artifact `11,369,120`, roundtrip `2.374201`
  - current `coprime_stride` baseline seed `2024`: artifact `11,265,584`, roundtrip `2.384133`
- Read:
  - xIELU survives the second seed on the harder proxy.
  - two-seed mean for `xIELU + coprime_stride`: artifact `11,366,545`, roundtrip `2.376563`
  - compared with the earlier two-seed `coprime_stride` baseline mean `2.382876`, this is a real quality gain.
- Decision: KEEP; finish the symmetric `q45` stack on this seed and then stop MLX-side proof work

## Export Stack Check — xIELU + `coprime_stride` + `q45`, Seed `2024`

- Goal: finish the symmetric `q45` stack check on the second confirmed `xIELU + coprime_stride` checkpoint.
- Setup:
  - export-only eval of `logs/fullshard_8l_dim496_mlp3x_coprime_xielu_100_seed2024_mlx_model.npz`
  - dataset `fineweb10B_sp1024`
  - `QUANT_INT6_LAYER_START=4`
  - `QUANT_INT6_LAYER_END=5`
  - `QUANT_INT6_TARGET=all`
- Result:
  - artifact `10,221,509`
  - float `val_bpb` `2.377860`
  - roundtrip `val_bpb` `2.378868`
  - roundtrip delta `+0.001008`
- Comparison:
  - same `xIELU + coprime_stride` checkpoint with baseline export: artifact `11,363,970`, roundtrip `2.378924`
  - previous `xIELU + coprime_stride + q45` seed `1337`: artifact `10,227,014`, roundtrip `2.374174`
- Read:
  - the best stack now holds symmetrically across both full-shard seeds.
  - two-seed mean for `xIELU + coprime_stride + q45`: artifact `10,224,262`, roundtrip `2.376521`
  - compared with baseline export on the same `xIELU + coprime_stride` checkpoints, that is about `1.14 MB` smaller with effectively no quality loss.
  - this is the strongest complete MLX pairing produced on the branch.
- Decision: KEEP; stop MLX-side screening and move this exact recipe to `1xH100` next
