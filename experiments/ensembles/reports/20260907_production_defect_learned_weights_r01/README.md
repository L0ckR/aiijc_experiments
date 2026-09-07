# Learned production defect weights

Completed in9.947s. Actualproduction14.389712622909837 replays exactly. Qualitybinary unchanged.

| Arm | Score | Δproduction | Paired95%CI |
|---|---:|---:|---|
| simplex3 None | 14.355385 | -0.034327 | [-0.08708133688751518, 0.021390013676994654] |
| simplex4_text 42 | 14.358285 | -0.031427 | [-0.08384314174322784, 0.02091407738987535] |
| simplex4_text 43 | 14.341113 | -0.048600 | [-0.10327771761814257, 0.011286181908016554] |

**Do not promote.** Convex binary-logloss weight optimization did not improve competitionF1. This tests one fixedobjective, not allpossibleblendingmethods. All48fits converged; textsharesroughly.029–.205 showtheoptimizer didnotignoretext.

Eachweight/thresholdfit uses complementary2/3 of3003fold0, eachheld1/3 evaluatedonce. Qualitysavedproductionexact; textonlyset/noisy/partial;otherlabelsreuse3sourcearm. No classweights,regularization,HPO orheldF1selection. Simplex3computedonce; text42/43arenotindependentdatasets. Reuseddevelopmentfoldandconditionalbootstraplimitgeneralization.

results.json contains48weights/thresholds andperlabelAP/F1/contributions. splits.npz stores fit/heldIDs; predictions.npz contains rawmixedOOFandbinaries. Source/config unchanged. No testCSV orLBupload.
