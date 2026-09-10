# Next single-encoder allocation: evidence before another model name

2026-09-10. Bounded read-only review of primary modern-VLM, twelve-view, TRELLIS, PointNeXt and distillation artifacts, plus current project conclusions. No new fitting, prediction/metric calculation, external-model recommendation or shared edit. The current GPU KD adaptation and CPU KD+shaded outcomes were not inspected or assumed here.

**Decision: there is insufficient evidence to queue a third speculative single-encoder branch before the current matched GPU continuation results. Keep the existing SigLIP-KD adaptation as the next decisive learning comparison. Do not substitute a new VLM name, a repeated12-view run or another expert/blend loop for that decision.** This does not mean that all possible visual/3D methods are exhausted; it means this review found no supported new branch that should displace the experiments already testing the strongest current hypotheses.

## Modern VLMs were actually tested

The old `ANALYSIS.md:366` statement that LFM2.5-VL-3B was queued is historical. It does not establish that a modern VLM has never been run. The following completed primary files resolve that ambiguity:

| Actual primary artifact | Measured outcome | What remains unsupported |
|---|---|---|
| `experiments/image_backbones/reports/20260907_qwen3vl4b_semantic_features_r01/results.json` | Qwen3-VL-4B-Instruct processed3074 objects into3×2560 pooled features in514.870 seconds; known16 descriptors reproduced exactly. | An extraction success is not a classifier gain. |
| `experiments/tabular/reports/20260907_qwen3vl4b_catboost_screen_r02/results.json` | Qwen3+geometry scored12.367707/12.423723, versus Qwen2+geometry12.795797/12.939533: **−0.428090/−0.515811**. | Newer generic VLM does not automatically improve this task. |
| `experiments/image_backbones/reports/20260907_qwen3vl4b_semantic_head_screen_r01/results.json` | Conditioned heads scored13.428869/13.286376 versus same-wrapper zero13.668494/13.313715: **−0.239624/−0.027339**. | Full-model improvement was not demonstrated. Historical abstract/set positives were narrower evidence. |
| `experiments/ensembles/reports/20260907_qwen3vl4b_defects_production_fold0_r01/results.json` | The fixed abstract+set10% addition on3003 originalfold0 rows gave **−0.014453/−0.010670** versus exact production control14.389713, with quality preserved. | Those screen positives did not justify the tested production addition. |

The sources `scripts/extract_qwen3vl4b_semantic_features.py` and `scripts/extract_qwen3vl4b_fold0_features.py` implement those completed feature branches; a source file alone would not have proved execution, but these result files do. Inputs were the original normal-map contact sheets and task-definition prompt, not newly acquired mesh observations.

Distinguish that evidence from task fine-tuning: `experiments/image_backbones/reports/20260907_vlm_sft_packed_r01/{config.json,results.json}` and its README describe **Qwen2-VL-2B** language-adapter SFT, with a frozen visual encoder. Scores improved from6.694428 to9.644945/9.564143, still far below strong image classifiers. Its fixed semantic-four expert addition was only+0.000933/+0.001510; all-defect additions were negative (`20260907_vlm_sft_expert_complementarity_r01/results.json`). I found no completed Qwen3 task-SFT counterpart in this bounded search. Thus “all Qwen3 fine-tuning failed” would be false, but novelty alone is insufficient reason to allocate the next GPU hour to it. LFM2.5 execution was not established by the inspected artifacts either; retain queued/unknown rather than infer a result.

## Other tempting repeats have specific counterevidence

- Actual new-view DINO6→12 scores were **13.057797→12.721112** and **13.104904→13.285665** in `experiments/image_backbones/reports/20260907_dino_twelve_view_screen_r01/results.json`: mixed **−0.336685/+0.180761**. This does not reject all possible cameras or preservation of local details, but simply rerunning “more views” is not a new information hypothesis.
- TRELLIS pooled latent heads gave **−0.011418/−0.310619**, and spatial latent CNNs **−0.318737/−0.628549** (`experiments/geometry/reports/20260907_trellis_{head,spatialcnn}_screen_r01/results.json`). These are tests of the selected SparseStructureEncoder/latent recipes, not of the whole TRELLIS generator, Gaussian representation or every mesh autoencoder. Preserve local label positives without claiming a successful full model.
- Native PointNeXt local tokens had a real positive small-screen result, but their frozen5890 full-score contrasts versus zero were **−0.050610/−0.264758** (`experiments/dino/reports/20260910_pointnext_frozen_extended5890_r01/output/results.json`). Local beating a worse mean-control on that extension did not repair the failed increment over the no-source control. This is not proof that every point encoder is useless.
- TripoSG's inspected CPU-feasibility report records deterministic preprocessing but no model execution because native query-sampling compatibility was unresolved. Do not classify that as a failed predictive experiment—or a ready untested high-score candidate. A fresh implementation/dependency effort would still need a new resource and information justification.

This review does not independently re-audit every CFD/surface/component variant; it does not infer a universal rejection from their family names or recommend reopening those broad families without a materially different input and matched control.

## Why the current experiment is the priority

The current original KD students score **13.921632/13.865476** on the pooled original outer-held procedure. Both metric blocks and raw quality ranking improved across all six outer×seed comparisons against matched hard training; the profile-permutation control further supports object-specific teacher correspondence under that loss. This is stronger relevant learning evidence than a new backbone's release date or a metadata-only3D capability claim.

The ongoing GPU experiment asks whether the same outer-safe teacher can guide a trainable SigLIP suffix beyond an equally continued frozen-head control. It directly changes what the single encoder can learn while retaining a strong reference. The CPU shaded branch tests additional representation using two encoders; even if positive, it will not by itself establish a better single-encoder solution. Keep those meanings distinct.

If the GPU contrast is mixed, stop its exact escalation as declared; do not infer that frozen input information is universally insufficient, or that another epoch count/model must fix it. Its actual per-block ranking, inference transport and matched-control outcomes are needed before choosing which limitation a further experiment should target. Useful parallel work is the already assigned teacher/student gap and error analysis, not an automatic third model campaign. No new threshold/expert/width grid is proposed by this review.

## The >19 gap remains unresolved, not bounded by the existing oracle

Stack7's14.252818 is neither a ceiling on what a student can learn nor a promise that its remaining gap is recoverable through head capacity. The binary oracle around18.37 in `20260910_seven_source_error_overlap_r01/REPORT.md` chooses among the existing finite set of binary answers using true labels. It bounds that restricted oracle construction; it is **not** a bound on continuous prediction signals, a newly trained model, new observations or the task's attainable score. Conversely, it is not a usable model or evidence that an implementable selector will approach18.37.

There is no demonstrated route from these artifacts to a single model above19. That is a limitation of current evidence, not a mathematical impossibility claim. Preserve the successful KD branch and narrower historical positives, finish the two currently informative comparisons, then allocate against their concrete failure or success mechanism. No new external model is proposed here, so no new license/download or approval step is required.
