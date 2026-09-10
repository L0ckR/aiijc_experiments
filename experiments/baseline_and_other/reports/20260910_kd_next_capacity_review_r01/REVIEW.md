# Next CPU allocation: information versus head capacity

2026-09-10. Bounded read-only review of actual width/fusion/distillation results, previous adversarial decisions and available feature-cache metadata. No fitting, inference, new teacher/student gap calculation, source changes or shared-document edits. The CPU gap analysis is being prepared separately; its results were not yet available and are not assumed here.

**Decision: at most one CPU candidate is worth preparing now: add the existing shaded CLIP representation through a baseline-preserving residual to the current strong SigLIP-KD student. Do not start another width, generic concatenation or loss sweep. This is a new conditional-information question on the successful KD procedure, not a claim that shaded CLIP, residual fusion or multimodal heads are themselves new.** The GPU backbone-adaptation experiment remains the main test that preserves a single visual encoder at inference.

## 1. The teacher gap does not diagnose insufficient capacity

The exact anchor is `experiments/siglip/reports/20260910_nested_stack7_distill_r01/output/results.json`, `pooled_outer_held.seed{42,43}.stack7_kd.score.score`: **13.921632 / 13.865476**. These are six audited single-student fits under the three original outer partitions, not the weaker hard-only or profile-permuted controls. The matching teacher's pooled score is **14.252818** at `experiments/ensembles/reports/20260908_nested_seven_producers_r02/evaluation/results.json`, `pooled.stack7.metrics.score`.

That difference could reflect missing representational information, teacher/student inductive biases, teacher optimization, training supervision or calibration. It is not a recoverable-capacity estimate. The teacher's extra sources are not proof that each source provides information absent from SigLIP. Likewise, the successful profile control establishes the value of object-specific targets under the fixed KD loss; it does not establish that a wider head will absorb all remaining teacher distinctions or approach19.

## 2. Attractive duplicates and their actual evidence

- `experiments/baseline_and_other/reports/colab_width_results.json` already compares width256 and512. Scores are **13.782449→13.634244** for seed42 and **13.760507→13.765873** for seed43. This is negative/nearly flat historical evidence, not the current KD protocol; it neither proves width cannot help KD nor supports calling width512 an untried breakthrough. It is lower priority than the current adaptation experiment.
- DINO-B+SigLIP and DINO-L-register+SigLIP feature heads already exist: `experiments/siglip/reports/dinob_siglip_feature_fusion/results.json` gives **13.717919/13.264310**, and `dinolreg_siglip_feature_fusion/results.json` gives **13.573872/13.707418**. These use historical active-feature408 configurations and are not matched to today's clean KD baseline. Their numbers cannot establish a current incremental benefit, and the broad “concatenate DINO and SigLIP” idea is not new.
- Earlier normalized CLIP+SigLIP positives were partly measured against weakened zero-input controls; the previous detailed review records the expanded near-tie with standalone CLIP. Structured joint-label heads, covariance pooling and geometry interaction gates also have completed mixed/negative results. Do not repeat those names as evidence of novelty. Joint probability KD itself is now completed and positive, not an unexplored suggestion.

These results argue against filling idle CPU time with arbitrary head variants. They do not mathematically exhaust all frozen-feature models.

## 3. The one retained source-specific premise

The completed shaded-residual extension, `experiments/dino/reports/20260910_shaded_clip_frozen5890_r01/output/results.json` (SHA `44ba10d2a65631d9cc02702736f09b778f02c81f98bbde74225ce1ac5e394be2`), records full-score deltas **+0.251957/−0.000769** versus its old DINO+SigLIP BCE control. Its exact full11 recipe correctly stopped escalation. Nevertheless, its defect contributions were **+0.121753/+0.067908 points**; that narrower observation should remain in the evidence base.

The proposed question is whether this source adds useful signal **conditional on the present SigLIP-KD student**, whose training supervision and outer protocol differ from that old experiment. The old result makes this more grounded than adding width because a teacher gap exists. It does not predict a gain, prove independent stability or authorize reviving the stopped old recipe.

The full cache already exists: `data/clip_l224_shaded_full/train_complete.json` records **8964×6×2048**. Its config names `vit_large_patch14_clip_224.openai` and `normal_shading=true`. This adds an existing rendering/encoder representation; it does not introduce new mesh measurements, new labels or an independently acquired raw modality. No GPU feature extraction is required for a CPU comparison.

## 4. Fixed candidate and exact reference

Prepare one jointly trained11-output classifier, using the exact original KD SigLIP head as its base. Preserve raw SigLIP inputs, dev-only geometry, original saved initial states and training orders, teacher tensors, loss mixture,40epochs/B64/CPU4, seeds42/43 and all three outer boundaries. Add a separate, fixed shaded-CLIP branch producing an additive11-logit residual, with no branch dropout and a zero-initialized final layer. Preserve the existing branch's fixed input normalization; do not renormalize or concatenate zeros into the base SigLIP pathway.

This requires **six candidate fits**, compared against the six already audited true-KD controls. The new disabled branch must leave the base forward, RNG and gradients unchanged; restore RNG after branch initialization and reuse the base training helper. If the implementation cannot preserve that baseline, it cannot claim the current original KD scores as exact matched controls. This is an ordinary concrete implementation requirement, not a request for another full baseline training campaign or an approval loop.

The candidate tests a source-plus-branch recipe. Capacity and joint clipping effects accompany the new representation, so a positive outcome would not isolate “information alone.” It is additive logit fusion trained jointly, not posthoc prediction blending and not explicit cross-modal feature interactions. Keep all raw endpoints before calibration and every recipe/binary before held metrics. Report both pooled full11 contrasts, every outer and both blocks; no selected seed, defect splice or loss/normalization/branch-width grid. Mixed or non-positive two-seed full results stop this exact candidate while preserving narrower observations.

## 5. Inference scope and priority limit

This candidate has **one learned joint classifier but two frozen visual encoders at inference**. It must not be described as the same single-encoder SigLIP student, or as compression of the whole teacher into one backbone. If the intended model constraint is strictly one visual encoder, do not prepare this candidate under a misleading “single model” label; the ongoing matched SigLIP adaptation already addresses that stricter objective. No additional CPU architecture is recommended merely to keep processors busy.

Preparation is reasonable while GPU work proceeds because the cache exists and there is retained, source-specific defect evidence. The forthcoming teacher/student gap analysis may sharpen the diagnosis, but must not be used to select favorable held profiles for this candidate. No model has been launched by this review, no stronger teacher rebuild is recommended, and the teacher/student score gap remains far short of a demonstrated route to19.
