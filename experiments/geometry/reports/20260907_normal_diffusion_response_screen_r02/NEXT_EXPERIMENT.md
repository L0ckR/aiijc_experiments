# Proposed independent Qwen3 defect-only check

The completed Qwen3 neural-head screen is posthoc evidence only. The actual selected-Sig reference audit is [independent_audit.json](../../image_backbones/reports/20260907_qwen3vl4b_semantic_head_screen_r01/independent_audit.json), not the freshly trained `baseline` arm in `per_label_diagnostics.json`. Against that actual selected reference, the conditioned Qwen3 probabilities show:

| Label | F1 delta, seeds 42/43 | AP delta, seeds 42/43 |
|---|---:|---:|
| `abstract` | contribution +0.044272 / +0.035123 | +0.040062 / +0.056527 |
| `set` | contribution +0.009503 / +0.008742 | +0.003593 / +0.000079 |

The proposed run must declare exactly `abstract,set` before reading any new labels. It must use the already saved `conditioned_42.pt` and `conditioned_43.pt` checkpoints from `20260907_qwen3vl4b_semantic_head_screen_r01`, and the two saved strong selected-Sig checkpoints as frozen inference models. Extract matching Qwen3 features and reconstruct the saved selected-Sig geometry/features for the 5,890 IDs outside the 3,074-row manifest, with labels unread until the cache/checkpoint/ID gates pass.

For each seed and label, fit only one defect threshold on the old calibration500. Quality probabilities and quality binaries are copied exactly from strong SigLIP; all eight other defect columns are copied exactly too. The candidate replaces only the two declared defect probabilities with the saved conditioned-Qwen3 probabilities, then applies the frozen old-calibration thresholds. Report each label's F1, AP, support and score contribution, plus the two-label defect contribution and a paired bootstrap CI against the unchanged strong baseline.

The test fails if either label's AP or F1 is nonpositive relative to the strong baseline in both seeds, or if the joint defect contribution is not positive in both seeds with an interval excluding no benefit. It must be described as one posthoc-selected two-label hypothesis evaluated on additional objects not used to choose this Qwen3 branch; those objects remain development data, not independent confirmation. Primary evaluation is original fold0. No threshold, label, weight, quality calibration, or seed is chosen after the new labels are read.
