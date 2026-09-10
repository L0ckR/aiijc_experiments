# Profile-permuted Stack7 KD control

## Execution

- Status: completed once; six fixed 40-epoch CPU fits completed in 297.791 seconds.
- Runner/config remained frozen at `3ccf0c8269a3bc4203af70c7ca0cd62dfe2187199f91e22d5ade67c876257c57` / `c658555113c024daed642ed1b9f718cb585670857456d05a4ed8d3c6ae72c79a`.
- All six checkpoint CPU replays had max absolute raw-probability error 0.0.
- The complete full-11-label profile maps and permuted T=2 teacher tensors were persisted before the first fit.

## Pooled outer-held deltas

| seed | comparison | score Δ | quality F1 Δ | weighted-defect F1 Δ | paired outer-stratified 95% CI |
|---:|---|---:|---:|---:|---|
| 42 | trueKD-permutedKD | +0.810939 | +0.046738 | +0.034356 | [+0.658437, +0.966463] |
| 42 | permutedKD-hard | -0.162443 | -0.006298 | -0.009946 | [-0.323561, -0.008812] |
| 43 | trueKD-permutedKD | +0.600628 | +0.036483 | +0.023580 | [+0.450932, +0.757210] |
| 43 | permutedKD-hard | -0.096321 | -0.007945 | -0.001687 | [-0.256770, +0.057519] |

The profile-permuted control retains label-profile-conditioned teacher supervision. These reused outer folds are development evidence and await the independently prepared audit; they do not select a seed, recipe, or promotion.

## Key artifacts

- `output/results.json`: `1b08f63025481bae37c857b201dcecec98375f235a845ebbb88af399935c8a60`
- `output/predictions.npz`: `61fbf9ebc4921b44407146566c089f780c72904c7e9b5bd4ad3ffa15a08c3096`
- `output/profile_permuted_teacher_before_fit.npz`: `103723adfd558fb76776c16e75658cefbf8319038985a3fe7d3b908846ac9157`
- `output/raw_all_six_before_calibration_labels.npz`: `eadc55395e69274c574898ce397432a7129557d1950f1b11d36448d878b2fcc9`
- `output/recipes_binaries_before_held_labels.npz`: `d14ac922047dc52e469eba86a91fceb458132136f7b09c3ec392050806bf6fe9`

## Outer blocks and raw-AP contrasts

Raw AP is reported separately from reconciled AP. `quality` is target 10; `mean defect` averages targets 0–9.

| outer | seed | true KD − permuted score Δ | true KD − permuted raw AP (defect mean / quality) | permuted − hard score Δ | permuted − hard raw AP (defect mean / quality) |
|---:|---:|---:|---:|---:|---:|
| 0 | 42 | +0.965344 | +0.060356 / +0.075326 | -0.413223 | -0.016896 / -0.037955 |
| 0 | 43 | +0.566110 | +0.047323 / +0.065638 | -0.144726 | -0.006698 / -0.031642 |
| 1 | 42 | +0.601114 | +0.049298 / +0.071960 | +0.152438 | -0.012931 / -0.023309 |
| 1 | 43 | +0.523640 | +0.046490 / +0.048050 | -0.066247 | -0.007695 / -0.006642 |
| 2 | 42 | +0.841794 | +0.056224 / +0.074642 | -0.243581 | -0.020102 / -0.016936 |
| 2 | 43 | +0.682459 | +0.055263 / +0.076368 | -0.064904 | -0.012386 / -0.025907 |

### Permutation coverage

| outer | dev rows | permuted rows | singleton rows unchanged | singleton fraction | full 11-label profiles |
|---:|---:|---:|---:|---:|---:|
| 0 | 3976 | 3911 | 65 | 1.63% | 139 |
| 1 | 4025 | 3953 | 72 | 1.79% | 136 |
| 2 | 3974 | 3895 | 79 | 1.99% | 141 |
