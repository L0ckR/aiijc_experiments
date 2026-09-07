# EfficientNetV2 diversity experiment

The current image ensemble consists of ConvNeXt Tiny, Small and Base.
This experiment tests a different backbone family using the unchanged
three-fold split and original geometry feature cache.

First gate: train only fold 0, then evaluate standalone validation and
contribution to the existing ensemble on the same IDs. Do not treat
one-fold results as full OOF performance. Remaining folds have not been
requested from the training script yet.

Started command:

```bash
.venv/bin/python -u scripts/train.py --data data/AIC_data --output models_effnet --backbone tf_efficientnetv2_s.in21k_ft_in1k --image-size 320 --folds 3 --fold 0 --epochs 8 --batch-size 2 --accumulation 8 --workers 2 --lr 2e-4
```

Seed 42; effective accumulation batch 16 objects. All parameters are saved
in `models_effnet/training_config.json`. Initial batches ran successfully
on the local GPU. No validation improvement has been measured yet.
Initial process PID: 198429; verify it before any restart.

## Prespecified fold-0 gate

`scripts/evaluate_image_candidate.py` compares candidate shares
0, .1, .25, .5, .75 and 1 against the existing four-source ensemble.
Quality alpha/rule remain fixed. Thresholds are fitted on two of three
stratified subsets within fold 0 and applied to the third. These are
diagnostics, not independent validation: checkpoint selection and original
ensemble weight selection already used fold-0 labels.

Before viewing results, the continuation criterion is an improvement of
at least .05 competition-score points at share .25, with positive improvement
also at share .1. Passing this inexpensive gate warrants training the remaining
two folds; it does not warrant promoting a final submission. Failure means
not spending compute on the remaining folds of this recipe.

The evaluation script checks probability validity, IDs and fold alignment.
Its two tests passed along with the existing suite (12 tests total).

## Completed fold-0 gate

Training exited 0 after eight epochs and wrote 3,003 held-out predictions.
Best checkpoint score before final TTA: 13.813586368747783.
The comparison completed successfully and is saved in
`models_effnet/fold_0_ensemble_comparison.json`.

| Candidate share | Cross-calibrated score | Change from baseline |
| --- | --- | --- |
| 0 | 14.255717 | 0 |
| .10 | 14.277312 | +.021595 |
| .25 | 14.306366 | +.050648 |
| .50 | 14.211365 | -.044352 |
| .75 | 14.028252 | -.227465 |
| 1 | 13.682220 | -.573498 |

The prespecified gate narrowly passed. This justifies completing folds 1
and 2, not declaring a significant improvement or promoting a submission.
The .25 blend improves quality F1 but slightly lowers weighted defect F1.
The full three-fold comparison remains pending.

Continuation launched sequential folds 1 and 2 with the same hyperparameters,
then `scripts/aggregate_oof.py` on successful completion of both. Shell PID
202456, initial fold-1 trainer PID 202462, tool session 6010. Training was
observed on CUDA with initial batches succeeding. Logs are
`reports/efficientnet_fold_1.log`, `reports/efficientnet_fold_2.log`, and
`reports/efficientnet_aggregate.log`. Check the live shell/trainer or tool
session before any retry. Existing checkpoints are protected by a pre-run
existence check. Fold 0 is retained and is not being retrained.

## Full OOF evaluation protocol

The evaluator now accepts `--fold -1`, requires complete validation IDs,
checks original fold alignment, and tunes thresholds on two original folds
before evaluating the third. It records pooled and individual-fold metrics.
The main comparison is the .25 share chosen by the preliminary gate; other
shares are exploratory. No weights or thresholds are exported by this audit.

A full end-to-end smoke run with the already completed runB predictions
succeeded. At candidate share zero it reproduced the baseline's all-OOF
calibrated score 14.535634963033335 exactly; with fixed quality rule/alpha
and held-out threshold calibration the baseline score is 14.463663577395529.
This differs from earlier audits that retuned quality blending as well.
Do not compare scores across those protocols as if they were improvements.
The test suite now has 14 passing tests, including original-fold separation
and rejection of incomplete three-fold assignments.

After `models_effnet/oof_image.csv` is successfully aggregated, run the same
evaluator with `--models models_effnet --fold -1`. It intentionally fails
until all validation predictions exist. Full OOF EfficientNet results are
still pending, and the leaderboard target remains unverified.

## Completed fold 1 (second original fold)

The existing trainer finished all eight epochs and final TTA inference,
writing `models_effnet/oof_image_fold_1.csv`. Best checkpoint score before
final TTA was 13.92597991706542 (epoch 2); epoch 8 scored 13.708049728676702.
The sequential queue then started fold 2 without restarting fold 1.

The same within-fold cross-calibration diagnostic completed on fold 1:

| EfficientNet share | Score |
| --- | --- |
| 0 | 14.614236 |
| .10 | 14.491060 |
| .25 (primary) | 14.597952 |
| .50 | 14.438431 |
| .75 | 14.168827 |
| 1 | 13.698500 |

The primary .25 share loses .016284 on this fold, unlike the preliminary
fold-0 gain of .050648. Evidence is mixed, not a confirmed improvement.
The third fold is already training to complete the planned OOF evaluation.
No submission was promoted or altered. Detailed results are saved in
`models_effnet/fold_1_ensemble_comparison.json`.

## Completed full OOF evaluation — candidate rejected

All three folds finished, and aggregation produced predictions for all 8964
training objects. Fold 2's best pre-TTA checkpoint scored 13.630487 (epoch 5);
epoch 8 scored 13.583460. Standalone all-OOF calibrated EfficientNet: 13.628835.

`scripts/evaluate_image_candidate.py --models models_effnet --fold -1`
completed successfully. Fixed baseline quality rule/alpha; thresholds fitted
on two original folds and evaluated on the third:

| EfficientNet share | Cross-calibrated score | Delta |
| --- | --- | --- |
| 0 | 14.463664 | 0 |
| .10 | 14.419392 | -.044271 |
| .25 (prespecified primary) | 14.372184 | -.091480 |
| .50 | 14.116798 | -.346866 |
| .75 | 13.714301 | -.749363 |
| 1 | 13.202902 | -1.260762 |

Both .10 and .25 lose on every original validation fold. The primary .25
also loses when thresholds are tuned on all OOF rows (14.508681 versus
14.535635). The preliminary single-fold gain did not generalize. Do not add
EfficientNet to the selected ensemble or spend GPU inference on this rejected
recipe. Full evidence: `models_effnet/full_oof_ensemble_comparison.json`.
These are validation diagnostics, not leaderboard results or independent
nested validation. Existing submissions and ensemble configuration are unchanged.

After queue completion, the existing watcher resumed the original FP32 replay;
it is now processing runB. No duplicate replay was launched.
