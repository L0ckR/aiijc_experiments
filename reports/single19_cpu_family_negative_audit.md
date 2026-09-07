# Frozen-feature classifier audit: no justified new promotion candidate

Read-only review after the full-feature kNN result. No additional fits, GPU work, downloads, or changes to pipeline sources. This is a resource-priority decision, not a theorem that all CPU classifiers have been exhausted.

Actual completed evidence on the shared compact development split:

| Mechanism | Observed score / result | Evidence |
|---|---|---|
| SigLIP PCA logistic | 12.847017 / 12.471849 / 11.824278 | fast_idea_validation.md, classifier-chain comparison |
| Full pooled logistic | 12.911335 / 12.028787 / 12.568055 | same, no-PCA section |
| PCA RBF kernel ridge | 12.967050 / 12.747048 / 11.962200 | same, kernel-ridge section |
| RBF SVM | 12.406429 / 12.898701 | same, SVM completion |
| Full pooled CatBoost MultiLogloss | 13.274512 / 13.219684 | siglip_raw_catboost/results.json |
| TabICL frozen in-context classifier | 11.884503 | siglip_pca_tabicl/results.json |
| Probabilistic classifier chain | 12.857367 / 12.546575 / 11.859557 | fast_idea_validation.md |
| Full PCA + geometry kNN | 12.545805; quality AP .666656 | single19_knn_full/results.json |
| Shared neural metric BCE | 13.325875 / 13.619748; quality AP .740251 / .752971 | same exact-ID saved controls |

The learned class-query attention, ordered-view classifier, cross-view Transformer, explicit covariance, label strata, topology branch, global geometry conditioning and joint defect-state models were also already tested. See single19_view_pool_history.md, single19_view_pool/README.md and single19_individual_registry_audit.md. Repeating these under another name is not a new family.

Search did not find shrinkage discriminant classifiers, spline/KAN heads or ExtraTrees. Absence of a previous run alone is insufficient justification: the first imposes class-distribution assumptions unsupported by these semantic features; the second adds capacity to a head already showing severe overfitting; the third overlaps the tested tree-family premise without evidence that random splits solve its representation deficit. These statements are prioritization hypotheses, not measured negative scores. No new run was launched merely to populate the registry.

The strongest observed clue is representation adaptation: frozen-head training loss drops from approximately .27 to .004 while validation worsens (single19_representation_ceiling_audit.md). Late-block plus pretrained pool adaptation reached fold1 cross-calibrated14.377655 (single19_pool_fold1_independent), whereas simply changing frozen-feature classifiers generally remains below the compact neural controls. Compact and full-fold values must not be directly ranked; a compact score cannot establish a full-fold14.34 improvement.

## Next GPU candidate when independently scheduled

Prefer the already identified full-view512 SigLIP late-block+pool experiment: it tests retained input detail that the384 pooled cache cannot recover, using the same pretrained encoder rather than another head sweep. No extra CPU family presently has stronger positive evidence. This is a recommendation to root, not another launch or claim of novelty over the existing registry proposal.

If that branch is already scheduled, the next distinct causal test is supervised **patch_embed + pool + existing head**, with frozen transformer blocks, against matched pool-only at384. The registry establishes patch_embed remained frozen even in the rejected all27-block fine-tune. Use identical source/fold1/seed/scheduler horizon, change only projection trainability, verify real nonzero projection gradients and unchanged frozen weights, evaluate cross-calibrated metric, quality/defect AP and paired CI. Frozen blocks still require backward activation flow, so this needs a measured memory smoke and must not be inserted into current source-hashed pipelines. No claim of >19 feasibility follows from this hypothesis.
