# KD plus shaded residual: independent outcome decision

2026-09-10. Read-only interpretation of the completed producer, the predeclared [DESIGN.md](DESIGN.md), actual model source and the completed independent audit. No new inference, training, calibration or metric calculation was performed for this review.

**Decision: stop escalation of this exact full-11 recipe. Preserve its modest quality-ranking evidence and the original positive KD branch. Do not select seed43, splice a favorable block, start a LayerNorm grid or replace the ongoing single-encoder GPU comparison with another residual experiment.**

1. **The strong control is valid; the primary improvement criterion is not met.** [Producer results](../output/results.json), `pooled_outer_held` and `comparisons`, record 12 completed fits in 721.876 seconds. All six zero models reproduce the original KD references. The planned rule required positive pooled full-score deltas for both seeds; the actual contrast is mixed:

   | Seed | Original KD / zero | Shaded | Full-score delta | Quality points | Defect points | Conditional 95% interval |
   |---|---:|---:|---:|---:|---:|---|
   | 42 | 13.921632 | 13.918321 | −0.003311 | +0.006605 | −0.009916 | [−0.062937, +0.060717] |
   | 43 | 13.865476 | 13.950573 | +0.085097 | +0.046287 | +0.038810 | [−0.002196, +0.168210] |

   Both intervals contain zero. Five of six outer/seed full-score contrasts are positive, but that descriptive count does not replace the pooled criterion: seed42 has outer deltas +0.037100/−0.083684/+0.046447; seed43 has +0.084083/+0.150640/+0.029483. The tiny negative is insufficient evidence of harm or uselessness; the combination of mixed totals, uncertainty and a second encoder is insufficient evidence for prioritized escalation.

2. **Retain the real partial quality evidence without changing the endpoint.** Raw quality AP improves in all six outer/seed comparisons. Pooled values are **0.775729→0.778481** and **0.777900→0.780611**. Pooled quality F1 also rises for both seeds. This is more specific than a blanket “no useful signal” conclusion, but not a demonstrated material full-score gain. Reconciled quality AP improves in only three of six outer/seed comparisons, so the raw-ranking result does not transfer uniformly through the fixed final recipe. Seed42 quality TP/FP changes **1065/591→1066/590**; seed43 changes **1024/525→1005/471**. The latter F1 gain comes with fewer detected good objects and substantially fewer false positives, not an overall recovery of previously missed good objects. No post-result quality-only replacement is evaluated here.

3. **Reproduction passed; uncertainty and selection history remain.** The actual [independent audit](../independent_audit/results.json) has `status: passed`, `all_twelve_raw_exact: true`, `all_twelve_binary_exact: true` and `zero_raw_binary_exact: true`. Its reported comparisons and intervals agree with the producer. These checks establish reproducible predictions and scoring, not a statistically established benefit. The intervals resample fixed predictions within outer folds; they do not account for model-search history or repeated use of these development folds. The unchanged teacher is meta-in-sample on outer development rows; that limits causal interpretation of KD but does not introduce a new treatment-specific teacher difference in this matched residual comparison.

4. **Do not infer that CLIP information is exhausted.** The executed [head](../../../../../src/shaded_siglip_kd_residual_head.py) uses `Linear(2048,256)→GELU`, mean/max/std pooling and a zero-initialized logit residual. Unlike the older [shaded head](../../../../../src/shaded_clip_residual_head.py), its new projection has no LayerNorm. This was a fixed candidate architecture, and the exact zero baseline protects the primary candidate decision. It is nevertheless a representation-plus-capacity-plus-optimization contrast, not an isolated test of shading information or an exact transfer of the older branch. The experiment cannot establish that missing LayerNorm caused the mixed result, and these outcomes do not justify an automatic normalization sweep. The shaded candidate also needs **two frozen visual encoders** at inference; it is one jointly learned classifier, not the single-encoder KD student.

5. **Allocation remains unchanged.** Keep original KD as the current matched single-encoder baseline and complete the already fixed GPU backbone comparison independently. Archive this residual recipe as completed, audited and not promoted; preserve its six raw quality-AP positives and the earlier shaded branch's partial defect evidence as separate findings. Neither 13.950573 for one seed nor these small deltas establish leaderboard improvement or progress to the >19 individual-model target sufficient to justify another expensive branch by themselves.

Artifact pins read for this decision:

- Producer `output/results.json`: `0d1270e34c4413414b1ef3e27d1658e1660c5ab234e662fbd0bdc5c31998ad71`.
- Independent audit `independent_audit/results.json`: `88ea2bef2238549c8e842098b3d61573bd68c753478737f5391bb403a78afcb3`.

No additional approval or audit round is requested.
