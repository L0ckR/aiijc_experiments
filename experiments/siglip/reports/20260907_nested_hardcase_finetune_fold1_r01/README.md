# Nested hardcase SigLIP fine-tune

Completed at2026-09-07 10:26:30 UTC. No large improvement and no submission promotion.

| Model / diagnostic | Quality F1 | Weighted defect F1 | Score |
|---|---:|---:|---:|
| Fixed frozen warm head | .691810 | .661398 | 13.532080 |
| Uniform-quality fine-tune control | .694527 | .652583 | 13.471104 |
| Inner-OOF-weighted fine-tune | .697034 | .653910 | 13.509436 |
| Weighted quality with control defects, diagnostic only | .700762 | .652583 | 13.533448 |

All rows use the same2965 original-fold1 IDs and the same three-way cross-calibration procedure, seed2026. The weighted student's paired score difference from control is **+.038332**, bootstrap95% [-.152222, +.238595]. It is **−.022644 below the fixed frozen initial model**. The quality-only hybrid diagnostic gives+.062343 versus control, interval [-.130722, +.256165]; it is not a promoted standalone model.

Quality average precision declined from.757592 to.749634. Against the control, the weighted student corrected6 FN and55 FP but introduced26 FN and14 FP. Thus net missed-good errors increased20 and false-good errors decreased41. The small thresholded F1 increase does not demonstrate a better quality ranking or a breakthrough in visual representation.

The experiment addresses a previously untested distinction. Earlier near-good weighting selected86% of its training rows; an earlier frozen-head curriculum used its own in-sample predictions. Here two teachers score held objects strictly inside the outer-training set: fold0→fold2 and fold2→fold0. No fold1 labels enter these teachers, the weights, warmstart fitting, or epoch choice. The resulting weights emphasize183/914 good and509/5085 low objects; both classes retain mean weight1.

A fresh all11 BCE warm head was trained for a fixed40 epochs on all5999 outer-training rows. Control and weighted students reload the same head and pretrained SigLIP, seed42, with the same sample order and one executed epoch from a three-epoch scheduler. The final four visual blocks are trainable; only quality loss weights differ. A separate weighted two-step smoke confirmed finite nonzero backbone updates. Each evaluated third receives calibration parameters fitted on the other two thirds.

Limitations: original folds and the statistical feature list have informed historical development. This is a controlled development comparison, not pristine evaluation. The new warmstart is weaker than historical selected strong candidates, so even a positive relative effect would not automatically improve the best model. This run has one training seed and one outer fold. The official training labels were not changed after qualitative case review.

Primary artifacts: [pair results](results.json), [initial model baseline](warmstart_baseline.json), [configuration](config.json), [actual commands and timing](executed_commands.json), [independent code/protocol review](independent_review.json), [nested training support](../20260907_nested_quality_hardcases_r01/experiment.json). Byte-identical report copies of held probabilities are retained as [control](control_oof.csv) and [weighted](weighted_oof.csv) for the Git archive. Student weights and original per-epoch held probabilities are under `experiments/siglip/models/20260907_nested_hardcase_finetune_fold1_r01/`. Input and source hashes were checked against final files; fixed-defect binary outputs were verified identical to control.
