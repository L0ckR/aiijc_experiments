# Frozen-feature augmentation coverage review

**Scope.** Read-only audit of prior synthetic-data, weighting, and invariance trials. It does not measure a new model. The target remains a single 11-output classifier; results below are reused-development evidence unless a source says otherwise.

## What has already been measured

| Proposed signal | Actual source and result | Decision for a fast repeat |
|---|---|---|
| Feature MixUp | `experiments/baseline_and_other/reports/colab_mixup_results.json`: same frozen context head, alpha .2. Seed42 `13.782449→13.490879`; seed43 `13.760507→13.723811`. `src/frozen_view_head.py:162` mixes all six views, geometry, and labels together. | Rejected; a new alpha/implementation would be a post-result sweep. |
| MixUp on DINO screen | `experiments/dino/reports/dino_screen_mixup/results.json` against `feature_screen_v1` selected: seed42 `13.355561→13.456168` (`+.100607`), seed43 `13.190331→13.031577` (`−.158754`). | Mixed; not a stable paired improvement. |
| Large feature dropout | `experiments/baseline_and_other/reports/feature_screen_dropout06/results.json`: `12.890311/13.006498`. | Rejected. |
| Train-time random four-of-six views | `reports/fast_idea_validation.md`, “Train-time random view subsets”: SigLIP `13.596270/13.365525` below `13.625639/13.546130`; DINO-L direction mixed. | Rejected. Do not rename it view dropout. |
| Quality-negative/hard-defect reweighting | `reports/single19_quality_strata_gate/paired_audit.json`: factor two gives `−.412047/+ .054250`, mean `−.178898`. | Rejected. |
| Training-prediction curriculum | `reports/single19_quality_curriculum/decision.json`: mean `−.150296`. | Rejected. |
| Feature-space hard/adversarial perturbation | `reports/single19_quality_feature_adversary/decision.json`: mean `−.130726`, AP falls on both seeds. | Rejected. This is the closest implemented hard-positive/negative-style training signal. |
| Normal-map flip / photometric invariance | `experiments/baseline_and_other/reports/20260908_shared_audit_review_r01/AUDIT_CLOSURE.md`: all reflection train/TTA cells were completed. Foreground-vs-legacy diagonal deltas `−.315657/+ .189664`; no stable universal improvement. | Exhausted for existing image-path ConvNeXt. Frozen DINO/SigLIP cache heads cannot test a new pixel transform without re-extraction. |
| Quality pair-ranking and supervised contrastive loss | `experiments/ensembles/reports/20260907_paired_siglip_quality_screen_r01/results.json` completed BCE-only, BCE+randompairs, and BCE+semanticpairs frozen-SigLIP quality heads for eight epochs, seeds42/43. Semantic pairs changed score versus BCE by `+.046594/+ .040891` and versus random pairs by `+.023377/+ .061750`, while quality AP was lower than both controls; the gate failed and the recipe was not promoted. No completed **SupCon-style** embedding contrastive objective was found. | The completed pair-ranking recipe is not a stable promotion. SupCon proper remains untested and could be a bounded contrast only with pair mining, loss weight, temperature, and forward path fixed before a run. |

`reports/external_methods_transfer_audit.md` independently records that random 4/6 view subsets lost for both SigLIP seeds and that existing cross-view consistency/pooling variants were broadly tested. It advises against repeating view dropping.

## Decision

The listed measured augmentation variants lack a stable paired gain on the existing frozen six-view caches: MixUp is negative or mixed, and feature dropout, random view removal, hard-row weighting/curriculum, feature adversarial perturbation, and the available normal-map reflection variants do not establish a stable gain. Supervised contrastive learning remains untested. This bounded inventory does not select a further augmentation recipe; it does not prohibit a future preregistered, fixed contrastive experiment.

A **new label-blind 3D descriptor or mesh-local observation** is one separately justified candidate for the next experiment, tested against a hash-pinned joint frozen DINO+SigLIP+geometry control. It should not be presented as synthetic data generation. This inventory does not establish that candidate as the only next experiment; it only provides no selected further augmentation recipe from the recorded trials.

## Strong joint frozen reference, for a future descriptor control

The completed direct DINO+SigLIP feature fusions are the relevant historical joint-reference family, but neither is a promoted baseline:

- `experiments/siglip/reports/dinob_siglip_feature_fusion/results.json`: `13.717919/13.264310`.
- `experiments/siglip/reports/dinolreg_siglip_feature_fusion/results.json`: `13.573872/13.707418`.

Their manifests use frozen caches, selected geometry, width256, eight epochs, seeds42/43 and no MixUp. Both had mixed deltas against the saved SigLIP reference `13.625639/13.546130`; they are historical context only. A new descriptor experiment must instead predeclare a same-source zero block and actual descriptor block with shared initialization/orders, train-only descriptor scaling, calibration500-only recipes, and separate raw/reconciled AP.

## Limits

This audit searches repository code, cards, logs, results, and review documents. It establishes coverage of recorded trials, not that every conceivable augmentation was attempted. No labels, scores, models, caches, or central documents were changed.
