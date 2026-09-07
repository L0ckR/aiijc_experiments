# Relative geometry head: original fold1 replication

**Completed; NO-GO for promotion of this unchanged recipe.** Relative geometry slightly decreases total score in both seeds against the same-width zero-relative control. This is a CPU single frozen-SigLIP/geometry head experiment, not a new ensemble or backbone fine-tune.

| Seed | Control score | Relative score | Delta | Conditional bootstrap95% |
|---|---:|---:|---:|---|
|42|14.016666904|14.013032662|−0.003634242|[−.179704,.209858]|
|43|14.062916671|14.042605441|−0.020311230|[−.163703,.148028]|

Intervals contain zero and are conditional on saved fitting/calibration; they do not establish harm or benefit. No strong-baseline comparison is available for this fold (`strong_baseline_metrics:null`). Runtime85.61s, CPU2, four final8-epoch runs. No checkpoint selection; model widths, initialization seeds, optimizer and epochs matched. Input geometry408 raw+108 relative; control zeros the108 standardized relative channels. Originalfold0 experiment is `20260907_relative_geometry_head_r01`; fixed36-column feature replication is `20260907_relative_geometry_features_fold1_r01`.

## Independent checks

`audit.py` independently reconstructed score from confusion counts for all4 saved predictions; all scores match to1e-12. Exact2965 unique IDs and11 target columns match originalfold1 labels. All4 checkpoint training ID lists equal the5999 originalfold0/2 objects. Saved raw medians, combined means/stds and cleaner columns exactly match independently reconstructed fit-only statistics. Relative reference IDs equal those5999, exclude all fold1 IDs, and contain zero self-neighbors for every query.

For each seed, the3 evaluation partitions contain992/992/981 held rows, each query exactly once. Calibration subsets have592/592/596 rows and are disjoint from the associated held subset. All12 alpha/rule/threshold optimizations were recomputed using only saved calibration labels/probabilities; all values and replayed held predictions match exactly. This is cross-calibration **within originalfold1**, not calibration on an entirely separate original fold. Runner snapshot hash equals execution hash. History has exactly8 epochs for each of4 runs.

## Per-label outcome

Exact supports, F1, FP/FN and weighted score contributions are in `per_label_comparison.json`. Contributions below sum with the remaining labels to the total delta; weights are evaluated-label support fractions for defects and10 for quality.

| Label | Score contribution delta s42 | s43 |
|---|---:|---:|
|quality|−.000838|−.013893|
|simple|+.007946|+.015012|
|lowpoly|−.001405|−.007077|
|noisy|+.003209|−.002159|
|abstract|−.020751|−.017444|
|open|+.008643|+.001781|
|set|−.010271|+.002234|

Simple improves in both seeds; quality and lowpoly worsen in both. This does not support selecting winning labels retrospectively as a validated new variant. Aggregate improvement did not replicate.

## Artifacts and limits

Primary metrics: `results.json`, pooled2965 rows and both fixed seeds. Saved `predictions.npz`, `probabilities.npz`, `splits.npz`, `evaluation_ids.csv`, four model checkpoints, source snapshot and SHA manifest are retained. Execute `.venv/bin/python experiments/siglip/reports/20260907_relative_geometry_head_fold1_r01/audit.py` from repo root to repeat this audit without training. `command.txt` preserves the original training command; `runner_snapshot.py` is archival execution source.

No training occurred during this audit. Historical feature selection and previous campaign use of originalfold1 prevent a pristine independent-validation interpretation. Bootstrap was not recomputed by the independent audit. This result neither establishes a general impossibility of semantic-relative geometry nor demonstrates progress toward>19. Central registry/EXPERIMENTS/ANALYSIS are maintained by root.
