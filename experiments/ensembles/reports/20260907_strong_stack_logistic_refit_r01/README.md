# Exploratory same-label logistic full refit

**Completed candidate; not submitted and not promoted as proven improvement.** Eleven StandardScaler+LogisticRegression(C=.1,max_iter1500,seed42) models fitted on all8964 baseOOF rows, each target using its three same-label SigLIP/DINO/stat clipped logits. CPU2,1.06s. Existing full-refit component probabilities produced669 test predictions, with exact source/ID/target order checks.

Calibration recipe: reconstruct each8964 row's saved same-label meta-held probability exactly once for seed42 and43, average raw probabilities, then optimize alpha/rule/thresholds against all8964 labels. Apply that fixed recipe to the11 full-refit model outputs. This fits an inference recipe: its full-calibration score is **not an independent evaluation**, and none is reported. Prior audited development deltas were+.038608/+.053191 with both95% CIs including0; those do not establish a confirmed GO.

Submission is `submission.csv`, platform header exactly `item_id,abstract,artifacts,intersection,lowpoly,noisy,open,partial,scale,set,simple,quality`, all669 unique canonicaltest IDs and0/1 values. Probabilities retain `p_OUTPUT:` target names. Original internal-prefix export is retained separately; only header was corrected, predictions unchanged. `execution_snapshot.py` matches the original training script hash; `runner_snapshot.py` includes corrected platform export for future reproduction.

Independent artifact audit reloads all11 models and matches predictions to1e-15, checks all8964 fitting scaler sample counts/means, reconstructs both seed-held arrays and recalibrates exactly, then reproduces binary submission exactly. Three reconstruction tests pass. SHA256 submission: `ff8f52b273d713dd9a1e9b01396ee8f6e2f0445f5b1ae0ac3809787603f097c3`.

Versus `20260907_stat10_defects_only_r01/submission.csv`, candidate differs in108 label cells across101 objects. Differences by label: abstract3, artifacts7, intersection16, lowpoly28, noisy2, open10, partial2, scale6, set13, simple13, quality8. This is disagreement, not an estimated improvement.

Epoch compatibility correction: every SigLIP/DINO OOF head selectedepoch3 from40, matching full-refit head3 with40schedule. DINO fine selected3/3/3 matches full-refit3. SigLIP full-refitfine1 matches OOFfold0 but folds1/2 selectedfine2. Exact12checkpoint metadata verification and history paths are in `20260907_strong_full_oof_stacking_r01/selected_epoch_audit.json`. Remaining SigLIP heterogeneity and historical base/global-feature selection limit interpretation of test transfer.

Sources,11 model coefficients/hashes, calibration, all fit/test IDs and complete input hashes are in config/results/calibration/manifest. `command.txt` is exact reproduction command; runner refuses overwriting completed artifacts. For audit only run `.venv/bin/python experiments/ensembles/reports/20260907_strong_stack_logistic_refit_r01/audit.py`. Best submission, source base models and central documents were not modified. No leaderboard request was sent.

## User-reported leaderboard result

2026-09-07 03:27 MSK: 14.267863462242612, delta versus best blend -0.315208. Candidate rejected. See leaderboard_result.json.
