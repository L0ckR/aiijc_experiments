# Production source/version audit

## Finding

No proven stale-file or model-version error exists in the `stat10 defects only` production reference. Its `.45 SigLIP + .45 DINO + .10 stat` values are fixed raw-probability coefficients for the ten defects; quality deliberately comes from the earlier `.5 SigLIP + .5 DINO` binary reference. These numbers do not encode checkpoint age.

All three validation sources have unique IDs and canonical `p_<TARGET_COLUMNS>` order. SigLIP and DINO each contain exactly fold0's 3003 IDs. The stat OOF contains all 8964 IDs and the exporter explicitly selects the same fold0 IDs. All test sources contain the same 669 unique IDs, finite probabilities in `[0,1]`, and canonical column order. Quality means `good=1`; the first ten positive labels mean the named defect is present.

| Source | OOF lineage | Test lineage | Recipe match evidence | Limitation |
|---|---|---|---|---|
| SigLIP | old BCE fine-tune fold0, selected fine epoch 1 | full refit, 8964 rows, fine epoch 1, SigLIP `.5/.5` normalization | fold0 selected epoch equals full-refit epoch; family/backbone/config match | full-refit manifest does not hash the checkpoint; later folds selected epoch 2 and are distinct models |
| DINO | old DINOv2-B336 fine-tune fold0, selected epoch 3 | full refit, 8964 rows, fine epoch 3 | selected epoch 3 matches every audited fold and full refit | manifest proves recipe/family, not checkpoint bytes |
| stat | `models_stat_v1` OOF, 8964 rows, fold0 subset used | same family full refit, 8964 rows, 800 iterations | run config and full-refit manifest both identify the same final recipe | feature selection predates OOF and is not nested; documented optimism, not stale substitution |

The exact production CSV remains the best recorded LB at `14.5830711803`. Replacing only old full-refit DINO with the newer mean fold1/2 DINO under the frozen blend/calibration scored `14.5818793643`, lower by `0.001191816`; the replacement models used only about two-thirds of training data. The same replacement inside the failed learned stack scored `14.2095156693`. These results do not prove that old DINO is universally better, but they do rule out claiming that the current DINO is an accidental stale source. The later near-good SigLIP scored `14.2531559311` as a single fold2 model, not a matched full refit, so it also does not prove a superior production replacement.

## Retrospective submitted-candidate audit

| Candidate | LB | Verified bug | Protocol limitation | Evidence status |
|---|---:|---|---|---|
| stat10 defects only | 14.583071 | none found | fixed global coefficients; reused fold0 development; stat feature selection not nested | intentional hashed reference |
| old SigLIP + new DINO fixed blend | 14.581879 | none found | new DINO is mean of two 2/3-data checkpoints; frozen old thresholds were not refit to the changed raw distribution | valid test counterfactual, not matched model comparison |
| stat10 all outputs | 14.517882 | none found | applied stat10 to quality although defects-only ablation was better; all-fold0 calibration reused for export | negative intentional ablation |
| strong same-label logistic stack | 14.267863 | no file/ID mismatch found | full meta models fitted on all 8964 OOF rows; final calibration optimized on all 8964 meta-OOF labels without independent evaluation; SigLIP OOF folds use selected fine epochs 1/2/2 but test full refit uses epoch1 | material transfer/calibration and OOF→test recipe mismatch, already disclosed |
| old SigLIP + new DINO fixed stack | 14.209516 | none found | changed DINO probabilities were passed through unchanged old logistic models and calibration; new DINO training size differs; the old stack itself was weak | invalid as evidence about DINO quality; valid rejected deployment counterfactual |
| near-good SigLIP | 14.253156 | none found | single fold2 model trained on folds0/1, own calibration, not full refit or matched against production ensemble | valid single-model submission; not replacement proof |

“Frozen threshold after changed probabilities” is a protocol limitation in both new-DINO counterfactuals, not a source-code bug: freezing isolated the model replacement, but it can understate a candidate that needs recalibration. Conversely, refitting thresholds on test is impossible; a fair replacement needs OOF predictions from the exact new recipe and calibration outside each evaluation partition.

## Weight validation recommendation

Use the existing disjoint outer fit/calibration/held fold0 protocol to compare the fixed `.45/.45/.10` defect blend and `.5/.5` quality rule against per-label learned three-source weights. Fit weights only on outer-fit, choose thresholds and quality reconciliation only on outer-calibration while including fixed outside confusion, and score once on outer-held. Keep the same splits and report direct paired deltas per label and in the original metric. Require consistent held improvements before freezing a transfer recipe. This overlaps the existing three-source LR/cross-calibration experiments, so it should be presented as a controlled re-evaluation with exact source mapping rather than a new method or pristine validation.
