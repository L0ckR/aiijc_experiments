# Remaining audit gaps after local fixes

This review separates a correctness obligation from optional evidence gathering. It uses the executed source paths, rather than treating a report name such as “corrected” or “nested” as proof of its protocol.

## Historical seven-source lineage

| r03 source | Actual artifact | What its OOF guarantees | What it does not guarantee |
|---|---|---|---|
| `siglip_current` | `experiments/ensembles/reports/20260907_strong_full_oof_queue_r01/oof_siglip.csv` | Each row was predicted by a fold model that excluded that row's original fold from gradient fitting. | The queue card explicitly says checkpoint/quality selection used held folds; fold recipes also differed (`grad_scale1024` on fold1 versus historical default `65536`). It is development OOF, not nested producer evidence. |
| `dino_current` | `experiments/ensembles/reports/20260907_strong_full_oof_queue_r01/oof_dino.csv` | Original-fold OOF prediction coverage. | Same queue limitation: held-fold checkpoint/calibration decisions are not isolated from the downstream outer held evaluation. |
| `stat_current` | `experiments/tabular/models/models_stat_v1/oof_geometry.csv` | Three-fold CatBoost/stat OOF rows exist. | Feature and model selection are historical development decisions; they were not rerun inside r03 outer training. |
| `convnext_base` | `experiments/baseline_and_other/models/models/oof_image.csv` | Saved three-fold image OOF with fold checkpoints. | The historical producer/search/calibration process is outside r03 and was not nested inside its held partitions. |
| `convnext_run_a` | `experiments/baseline_and_other/models/models_runA/oof_image.csv` | Saved three-fold image OOF with distinct run-A checkpoints. | Same historical selection limitation; it is a separate producer, not an independently nested outer-fold fit. |
| `convnext_geometry` | `experiments/baseline_and_other/models/models/oof_geometry.csv` | Saved three-fold geometry OOF aligned to the baseline bundle. | Historical CatBoost/feature choices were not rebuilt within r03 outer folds. |
| `convnext_run_b` | `experiments/ensembles/models/models_runB/oof_image.csv` | Saved three-fold image OOF with run-B checkpoints. | Same historical selection limitation; no nested reproduction of run-B decisions. |

`20260908_strong_complementarity_r03` is still useful: it refit every meta LR against the correct separate stat10 baseline and matched v2 calibration, saved the models/raw arrays/splits, and measured seven-minus-three as approximately `+.15` in both seeds. Its card correctly calls that result descriptive. `20260908_outer_nested_stack_quality_r02` is a genuinely stricter outer evaluation, but it trains new heads from frozen SigLIP/DINO embeddings and fixed geometry; it is not a nested version of these seven historical producers.

## Smallest exact nested seven-source repeat

An exact claim requires rebuilding all supervised producers within every outer split. A defensible minimum is:

1. Freeze the three original outer folds and all seven producer recipes, checkpoints horizons, seeds, feature definitions, and preprocessing before scoring.
2. Within each outer train, split `dev/cal` before any supervised producer fit. Keep outer held and cal labels unavailable to producer/model selection.
3. On `dev`, create three inner-OOF predictions for each of the seven producers and fit the same-label meta LR only on those inner-OOF rows.
4. Fit one additional dev-only instance of each producer. Use it to predict both cal and outer held. Apply the already fitted meta model to both; fit the separate-block v2 recipe on cal and score outer held once.
5. Save all producer checkpoint states, exact train/cal/held IDs, raw inner/cal/held probabilities, meta states, and recipes. Compare seven versus three under the identical partitions and calibration.

This is **84 producer fits**: `3 outer × (3 inner + 1 dev) × 7 sources`. Five image producers (SigLIP, DINO, ConvNeXt base/A/B) account for **60 GPU fits**; two geometry producers account for 24 CPU fits. The historical SigLIP/DINO recipes include frozen-head warmup plus partial fine-tuning, so substituting cached supervised OOF logits or a cheap LR on frozen embeddings would change the experiment. Wall time cannot be honestly pinned from the mixed historical runs, but fit count and accelerator requirement make this a multi-GPU-run study, not a bounded CPU check.

No local CPU-only runner is proposed as an “exact seven-source nested repeat.” Reusing the seven saved OOF files and nesting only the meta LR would reproduce r03's remaining limitation. A CPU study using label-free frozen embeddings has already been completed under the distinct three-source nested experiment and should retain that name.

## Mandatory versus optional — updated after local pinned r03

| Item | Classification | Reason |
|---|---|---|
| Keep r03 and historical seven-source conclusions explicitly descriptive | **Mandatory, satisfied** | Otherwise the saved-producer leakage limitation would be hidden. Current r03 and closure wording do this. |
| Do not call the new three-source frozen-head experiment “historical seven-source nested” | **Mandatory, satisfied** | Producer identities and training protocols differ. |
| Verify the corrected local pipeline under exact Colab dependency pins | **Satisfied for the requested local execution** | Local pinned r03: 669 objects, all 11 binary columns and final CSV bytes exact; independent recipe audit PASS. Prior Colab raw mesh features are reused with explicit hash lineage. Raw component probabilities differ slightly across Torch versions. |
| Execute recovery on actual remote Colab hardware | **Separate unverified platform check** | Local output portability is verified. Actual remote hardware inference is not. It is not a blocker to the requested local work; a formal remote-platform requirement would need separate evidence. |
| Preserve exact production baseline/source semantics in new comparisons and exports | **Mandatory, satisfied locally** | Historical baseline/coupled stat10 and separate best stat10 replay exactly; geometry exports preserve all ten production defect columns bit-for-bit. |
| Run the 84-fit historical seven-source nested study | **Optional research unless an independent causal seven-source gain is claimed** | Current documentation no longer makes that claim. It is valuable confirmation, but it is not required to keep the corrected descriptive result. |
| Further reflection/spatial/geometry model searches | **Optional research** | Code defects and missing-run complaints have been addressed; completed screens do not create a stable promotion claim. Further work tests model quality rather than repository correctness. |

The requested local pinned-runtime reproduction is complete. The largest unresolved validation question is the historical seven-source stack: its gain remains descriptive until supervised producer nesting is tested. Additional robustness questions are transformed/near-duplicate grouping and confirmation of fixed candidates beyond repeatedly reused development folds. These are evidence gaps, not demonstrated new implementation defects. Actual Colab hardware execution remains separately unverified.

## Execution update — fixed seven-family campaign started

The user approved this next validation step. `experiments/ensembles/reports/20260908_nested_seven_producers_r02` now runs actual local GPU and CPU training under the 84-fit protocol. All 84 job contracts and 48 pinned inputs passed an independent prefit audit. Two completed CPU producers from r01 were retained after exact checkpoint replay; r01's failed coordinator expected a different checksum field name, so a separately versioned verifier fixed that metadata issue without discarding valid fits.

This is a nested study of seven fixed model-family recipes, with a matched three-source baseline. It cannot recreate all historical selection decisions exactly: the target-selected 408-feature list is excluded in favor of the full label-free feature universe with fit-only preprocessing, and the recovered ConvNeXt architectures receive explicitly preregistered new eight-epoch budgets because historical training horizons were unavailable. SigLIP/DINO heads and fine-tuning are new for every fit.

Five training-only memory probes passed. A separate pinned supervisor gates the first full checkpoint of each GPU family by independent raw-probability replay before continuing the remaining jobs. Scoring waits for all 84 validated artifacts. The historical gain remains descriptive while this work runs; no new score or LB confirmation exists yet. Near-duplicate grouping and reused-development limitations remain open after this launch.
