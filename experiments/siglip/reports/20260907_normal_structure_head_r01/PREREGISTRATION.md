# Preregistered normal-structure single head

**Prepared only; training has not run.** Compare all66 fixed normal-structure measurements with66 zero channels in an otherwise matched single frozen-SigLIP/geometry head. Cache extraction is a separate run. No feature ranking by diagnostic SMD, label selection, epoch selection or architecture search is permitted by this preregistration.

Fixed protocol: seeds42/43,8 epochs, final checkpoint; AdamW lr.0005 weight_decay.01, cosine schedule, batch64, weighted BCE exactly as previous relative-geometry head. Frozen original six-view SigLIP tensors feed the same FrozenViewHead;408 existing selected numerical geometry columns plus66 extra channels. Both variants have identical474-channel geometry width; control zeros extra channels after standardization. Cleaning, imputation and scaling fit only5961 originalfold1/2 objects; standardized geometry clipped[-10,10]. Hold originalfold0,3003 objects.

The complete66 names and order are pinned in `config.json`, sourced from the diagnostic's declared complete schema, with no use of its SMD ranks. Loader accepts a label-free per-object `item_id` (or `ids`), `features` and `feature_names` NPZ, checks exact unique ID sets and finite8964×66 values, and aligns by ID. No NN/reference fields are required or fabricated. Those concepts do not apply to per-object rendered measurements.

Use the existing `20260907_current_full_stacking_fold0_r01` splits unchanged. Baseline NPZ is used only for held IDs and label equality, not baseline probabilities/predictions as inputs or tuning signals. Each seed uses three disjoint cal/held partitions, every held query predicted once; alpha/rule/thresholds optimize calibration rows only. Primary outcome: pooled3003 competition score difference versus same-seed zero66 control, with both seeds reported. Score is10×quality F1 plus10×support-weighted F1 of10 defects. Conditional bootstrap and per-partition scores remain descriptive. A positive fold0 result requires unchanged replication on another original fold before promotion.

## Confound limitation

Root's `20260907_normal_structure_confound_audit_r01` reports density-area correlation .8801. Adding foreground mean/std shrinks noisy density SMD1.184→.471 and coherence1.044→.592; quality density−.663→−.083. Therefore any gain cannot automatically be attributed to new morphology information independent of object size/coverage.

Existing selected raw geometry already includes `occupancy_mean/std/min/max`, `render_occupancy_mean/std/min/max`, `render_view0..5_occupancy`, `view_occupancy_ratio`, and `render_bbox_mean/std/min/max`, plus gradient controls. Exact existing column list is in `existing_occupancy_controls.json`. These use differing preprocessing from eroded normal foreground, so their presence does not establish complete confound removal. All66 extras are retained unchanged; no new columns or label subsets are added after this observation.

## Readiness and reproduce

Runner: `scripts/normal_structure_head_probe.py`; config/command are here. **`audited_extra_sha256:null` is an explicit execution gate**: after the complete normal cache audit passes, populate its verified SHA256. Runner checks it before creating model outputs. This avoids coupling to an unconfirmed audit JSON schema. No training command has been executed during preparation, no model/results placeholders created.

Preparation validation: `.venv/bin/python -m unittest discover -s tests -p test_normal_structure_head_probe.py` —6 tests pass for alignment without NN metadata, bad IDs/shape/names, nonfinite rejection, fit-only scaling and unaudited/changed cache rejection. `--help` parses. Full real-cache alignment/provenance audit remains pending. `validation.json` records preparation checks only.

Training command is in `command.txt`, to be run only after cache audit. Historical global feature selection and repeated campaign use of fold0 prevent interpreting this as pristine independent validation or leaderboard evidence. Central registry/ANALYSIS are parent-owned. Prior relative-geometry runner and snapshots are unchanged.
