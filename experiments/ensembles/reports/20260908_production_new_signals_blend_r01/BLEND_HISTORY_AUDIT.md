# Production blend history audit

This is a read-only reconstruction of the current leaderboard reference and the relevant blend failure modes. It does not fit weights, inspect test labels, or claim a new score.

## Exact production reference

The best recorded submission is `experiments/ensembles/reports/20260907_stat10_defects_only_r01/submission.csv`, SHA256 `6f58e5c92515d34205ae47b29b0d06db74fcc832be4e8aea643e46a462498720`, with the user-reported leaderboard score **14.583071180279628**. It is a binary splice:

- quality is copied exactly from `output/spreadsheet/full_refit/submission_blend.csv` (SHA256 `d0b2383581d988b07ce1dfc8152bdbde6b91b186e5823559c303d59c0bf044e0`);
- the ten defect columns are copied from `experiments/ensembles/reports/20260907_fullrefit_stat_pair_r01/submission_stat10.csv` (SHA256 `5023ad661becb463f095ec0dd426f9b7f76b1907ea578e84cec83a293eeb6536`).

All three CSVs contain 669 unique IDs and the exact canonical submission column order. The production file differs from the old 50/50 submission in 44 cells across 41 objects, while its quality column is byte-for-byte unchanged.

The old quality source is the full-refit raw mixture `0.5*SigLIP + 0.5*DINO`, reconciled with `alpha=0.95`, `rule=product`, and the 11 thresholds in `output/spreadsheet/full_refit/blend.manifest.json`. The stat10 defect source uses raw weights `[0.45 SigLIP, 0.45 DINO, 0.10 stat]` and the frozen all-fold0 recipe in `20260907_fullrefit_stat_pair_r01/stat10.manifest.json`. The final splice deliberately discards stat10's quality decision.

The local comparator is `20260907_stat10_defects_only_r01/crossfit_predictions.npz`, SHA256 `06534b20256ab45765b9e93a699f395f83151c8856559bc9cb36c1f30a890e11`, keys `item_id[3003]` and `prediction[3003,11]`. It scores **14.389712622909837** on reused fold0. Its parent `20260907_fullrefit_stat_pair_r01/crossfit_predictions.npz`, SHA256 `1f184a6a49e6f424f677db854704de464b71625759362222411a5a8f18e1f21d`, contains `item_id`, `baseline`, `stat05`, and `stat10`, all binary arrays on the same 3003 rows.

## Raw source lineage

| Block | Fold0 validation probability source | Full-refit test probability source | SHA256 validation / test |
|---|---|---|---|
| SigLIP | `experiments/siglip/models/models_siglip2_finetune/oof_image_fold_0.csv` | `outputs/full_refit/siglip/result/probabilities.csv` | `5f41e72ef0a1f4f7048e61f3a75eb8319f4e7610503c46f6139b973754e4a249` / `3b9d2b757334e141c7ca25dd290c1de9242fdd2378ce06dd2bea8a7ecf05e709` |
| DINO | `experiments/dino/models/models_dinov2_finetune/oof_image_fold_0.csv` | `outputs/full_refit/dino/result/probabilities.csv` | `7d9bb4dba119922fbed7142fb90c499cf61b564fa4c6c2d408c10c6c5334bc44` / `77768214869e77bd4428721c548a980c1a57fd507e57d69da9f110a58df61cb9` |
| stat | `experiments/tabular/models/models_stat_v1/oof_geometry.csv` | `experiments/tabular/models/models_stat_v1/full_train/probabilities.csv` | `cf7c892f2efe2196077230608ac84bd1766732be1b417b6dd8599b3ca015e5f2` / `0fff0d7bfc5d7b11396cd4dc0df21c8a0f6dd749fe00aee6e12b7d4cd2932250` |

The two image validation files contain exactly 3003 unique fold0 IDs; stat contains 8964 unique OOF IDs and is indexed to fold0. Every test source contains the same 669 unique IDs. All use columns `p_<TARGET_COLUMNS>` in canonical order. The manifests state that each test component is a full refit on 8964 rows.

These are the historical old SigLIP and old DINO production models. They are not the `selected_42/43.npz` frozen-head controls used by many 3074-row screens. A positive delta over a selected frozen head cannot be added to stat10. Likewise, later partial-data DINO or near-good SigLIP artifacts are not drop-in version upgrades. No stale-file or ID-order error is proven in the 14.583071 reference.

## Previous failure modes that matter now

1. **Coupled quality by accident.** `enforce_quality_consistency` reads all ten defect probabilities. Passing the stat-augmented tensor while replacing only column 10 still lets stat or a defect expert change quality. A production-quality arm must use a separate all-11 quality tensor and a separate 10-column defect tensor through `src/block_calibration.py`. Both `strong_complementarity_r01` and the executed r02 source retain this problem: r02 replaces only raw column 10 with the 50/50 value, then reconciles the full stat-augmented tensor. Its name and report description overstate the correction.
2. **Stale calibration after changing probabilities.** Reusing absolute thresholds from old probabilities on a new model or blend is a deployment counterfactual, not a fair model comparison. This affected interpretation of the submitted new-DINO counterfactuals and the failed full stack. Thresholds must be fitted on the prescribed calibration partition for the exact raw recipe, then frozen for held/test inference.
3. **Wrong control strength.** PAQA, surface-boundary, DINO12, Qwen, and text screens often compare with a matched single-head control. The actual production control is the raw old-SigLIP/old-DINO/stat blend plus the exact stat10 binary output. Require zero-weight reconstruction of that output before evaluating any increment.
4. **OOF/test recipe mismatch.** The seven-source stack combined heterogeneous OOF checkpoints and transferred aggregated thresholds to different full-refit estimators; its low LB is not evidence that every source is harmful. Each proposed signal needs an OOF producer and test producer with the same feature, model, and preprocessing recipe.
5. **Development selection.** New-signal labels and arms were discovered on reused screen/fold0 rows. Conditional bootstrap intervals on those rows do not undo label/arm selection. Report them as development evidence, not independent confirmation.

`scripts/production_text_softblend.py` is a useful guard pattern: it rebuilds the `.45/.45/.10` raw production tensor, fits defect thresholds only on the two calibration parts, freezes quality from the saved production binary, and requires zero-weight exact replay. `scripts/qwen3vl4b_defects_production_fold0.py` likewise preserves quality and nonselected columns and checks zero replay. Both remain fold0 development evaluations; neither establishes test improvement.

## Protocol recommended for the new blend

Run a small, declared set of ablations against the exact stat10 binary baseline: PAQA quality only; surface-boundary selected defects only; DINO12 selected defects only; and their union. Use a fixed small weight such as 0.10 only where it was already declared. Do not reinterpret a fixed weight as learned or search additional weights on the evaluation rows.

For a learned alternative, use three outer held partitions. Within each outer complement, fit constrained per-label weights on an inner fit subset, choose thresholds and the quality reconciliation rule only on a disjoint inner calibration subset, then score once on outer-held. Include the fixed stat10 recipe and zero-weight arm in every partition. Fit quality and defects as separate blocks. Report every partition, pooled out-of-partition predictions, per-label contributions, and paired intervals; do not select labels or methods after seeing outer-held results.

Before any test export, require all of these guards:

- unique and identical item-ID sets, explicit reindexing, canonical probability and submission columns;
- finite `[0,1]` raw probabilities, binary outputs, and exact 669-row template order;
- source and manifest hashes pinned for OOF, test, preprocessing, model, calibration, and runner;
- zero-weight fold0 replay exactly equals `crossfit_predictions.npz`, including quality;
- zero-weight test replay exactly equals the SHA-pinned 14.583071 CSV;
- quality-only arms leave all ten defect cells exact; defect-only arms leave quality and unselected defects exact;
- thresholds are generated for the exact blend on label-separated calibration data and never inherited from another probability distribution;
- OOF and test producers have matching recipes; any mismatch blocks a promotion claim;
- write a new submission path and compare cell/object changes to the reference; never overwrite the best CSV.

The historical full-export calibration used all 3003 fold0 labels after crossfit evaluation. That is valid as a frozen deployment recipe but is not an independent estimate. A new learned blend should earn its recipe through the held protocol above before its final all-development refit and test export.
