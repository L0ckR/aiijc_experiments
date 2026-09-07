# Quality feature-adversary: fixed recipe rejected

A new bounded hypothesis tested input-feature sensitivity of the single frozen-SigLIP joint head. Quality BCE supplies the worst perturbation direction within standardized RMS radius0.05; defect losses use clean features. This differs from the closed SAM weight perturbation, dropout consistency and discrete view subsets. It adds no input information and may perturb features outside the physical image manifold.

| Seed | Control score | Adversarial score | Control quality F1 | Adversarial quality F1 | Control QAP | Adversarial QAP |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 13.325875 | 13.208835 | 0.677419 | 0.674556 | 0.740239 | 0.702358 |
| 43 | 13.619748 | 13.475337 | 0.698113 | 0.693750 | 0.752971 | 0.699462 |

Mean score delta **−0.130726**, paired95% CI **[−0.558966,+0.278036]**,1000 replicates. Both quality AP deltas are negative (−0.037881,−0.053509). **No promotion or radius rescue.** The interval includes zero, so this is a failed gate rather than conclusive evidence of harm.

Matched same architecture/initial parameters/minibatches/dropout RNG and two forwards;8 finalepochs,batch64,seeds42/43. Train1553/cal500/screen1021 exactly matches previous compact screens. Feature perturbation scales and geometry preprocessing fit only train; all thresholds/quality-rule selection use cal only. Two CPU tests passed, independent source review passed, saved score/AP and every artifact SHA were replayed. Runtime96.6seconds,CPU2threads,noGPU.

Reproduction code: scripts/single19_quality_feature_adversary.py and src/single19_quality_feature_adversary.py. Protected run artifacts/checkpoints/calibration parameters: reports/single19_quality_feature_adversary/. Machine review: reports/single19_quality_feature_adversary_review.json. Reused screen is not untouched validation and does not support a19-point claim.
