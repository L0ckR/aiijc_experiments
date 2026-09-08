# Planned geometry-to-production fold0 transfer

## Question

Does the newly refit all-geometry head add signal to the actual stat10 production raw sources on the same original fold0 rows, beyond the matched zero-extra-feature head trained with the same architecture, order, folds, seeds, and budget?

This is a reused-development fold0 comparison. It is neither global nested validation nor evidence about fold1/fold2 SigLIP checkpoints. The only admissible SigLIP and DINO inputs are the historical fold0 OOF producers listed in `20260907_fullrefit_stat_pair_r01/config.json`; both were trained without original fold0 labels. New geometry and zero-head fold0 predictions must come from models trained on original folds 1+2 only.

## Frozen protocol

1. Before labels are read, require a safe NPZ with 8,964 unique Unicode IDs, exact original fold assignments, finite `[0,1]` arrays, and the two seed predictions for both `geom2` and `zero`. Require producer metadata for every fold and seed: held fold, exact training-ID hash/count, checkpoint hash, source/config hash, and feature/scaler provenance. For fold0, assert that every training ID has fold 1 or 2 and every predicted ID has fold 0.
2. Align all sources by unique `item_id`; require exact equality of the 3,003 fold0 ID sets and canonical 11-label column order. Do not use positional alignment.
3. Reconstruct production raw blocks in float64:
   - quality source, all 11 channels: `0.5*oldSig + 0.5*oldDINO`;
   - defect source, first 10 channels: `0.45*oldSig + 0.45*oldDINO + 0.10*oldStat`.
4. Use the same deterministic three `calibration_splits(y)` partitions (`MultilabelStratifiedKFold`, seed 2026) for every arm. On each partition, fit a fresh version-2 block recipe on its calibration rows and apply it once to held rows. The unchanged block must receive byte-identical raw input across baseline and candidate; assert its held binaries are exact rather than relying only on equal scores.
5. Fixed weight is 0.10. For a quality arm, replace only the quality source with `0.90*production_quality + 0.10*head` and keep production defects exact. For a defect arm, replace only the ten-channel defect source with `0.90*production_defects + 0.10*head[:,:10]` and keep production quality exact. No combined arm, grid, per-label choice, or held-driven selection is authorized.
6. Run the identical quality-only and defect-only arms for the averaged zero head and averaged geom2 head. Primary contrasts are `geom2_quality_10 - zero_quality_10` and `geom2_defects_10 - zero_defects_10`. Comparisons against production baseline are secondary transfer diagnostics.
7. First replay the historical v1 coupled recipes with the historical default CSV parser: `.5/.5` must equal saved `baseline`, and `.45/.45/.10` must equal saved `stat10`. Their expected scores are respectively `14.370635167082106` and `14.409455959533723`. Construct the actual best stat10 reference by copying the saved baseline quality bit over the ten saved stat10 defect bits; require score `14.389712622909837`. This source-identity gate is distinct from the v2 baseline used by every causal arm. A failure blocks interpretation.

## Saved diagnostics

Save aligned IDs and labels, split indices/ID hashes, raw quality and defect arrays for every arm, each fold-specific v2 recipe, and pooled binaries. Report:

- total score, quality F1, support-weighted defect F1, and their additive contributions;
- per-label F1, AP from the raw score belonging to that label's block, support, TP/FP/FN, and changed cells;
- exact changed-cell counts by label versus both zero and production;
- 1,000-row-bootstrap percentile intervals for total-score delta, computed from fixed pooled predictions without refitting;
- exact equality checks for untouched blocks and baseline replay;
- source/config/checkpoint/scaler hashes and producer train/held ID checks.

The same 3,003 rows have been used repeatedly for development, and calibration partitions are not independent datasets. Conditional bootstrap intervals quantify row sensitivity of the fixed predictions; they do not repair repeated screen use or establish expected LB gain.

## Pre-execution blockers

- Do not execute until the OOF package and its completed producer metadata are immutable and hashed in the final config.
- Reject a package that supplies only full-refit predictions, lacks fold-specific training IDs, or trained the fold0 producer on any fold0 row.
- Do not substitute fold1/fold2 SigLIP or DINO heads: their comparable checkpoint-selection provenance is not established here.
- Do not label this “globally nested”: only the new geometry/zero producers exclude fold0; historical production sources retain their documented development history.
