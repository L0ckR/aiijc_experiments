# Relative geometry single-head probe

One frozen SigLIP + geometry head predicts all11 labels. Four models were actually trained: same-width zero-relative control versus108real relative features, seeds42/43,8fixed epochs. Gradient fitting uses5961originalfold1/2 rows;3003fold0 rows are excluded from fitting and nearest-reference sets. Relative-reference query self IDs are excluded. Original stat-column selection and this development fold were historically reused; this is exploratory evidence.

| Seed | Zero-relative control | Relative geometry | Δscore | Conditional paired95%CI |
|---|---:|---:|---:|---|
|42|13.951590|13.920507|−0.031082|[−0.225716,0.147513]|
|43|13.764032|13.891733|+0.127701|[−0.068889,0.324324]|

No model/epoch/variant was chosen by held labels. The fixed final checkpoint was calibrated on each saved calibration subset and scored on separate held rows. Both models have the same parameter dimensions; control zeros only the108new inputs.

Decision: NO-GO for promotion. Simple F1 improves+.006872/+.012515 and set+.024292/+.006753 in these two seeds, while abstract decreases−.012758/−.011011; these per-label observations are posthoc, not permission to splice labels using the same held data. A fresh-fold exact recipe check is needed before label-specific claims. Lowpoly/quality signs remain mixed.

[Results](results.json), [all per-label deltas](per_label_comparison.json), [card](experiment.json), [shared analysis](../../../../ANALYSIS.md). Test raw cache invariants:3tests in the feature run passed. Root independently recomputed per-label and pooled scores; independent audit is saved separately when complete.
