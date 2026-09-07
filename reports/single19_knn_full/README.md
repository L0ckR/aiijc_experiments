# Full-feature nearest-neighbor gate: rejected

Deterministic single model, CPU two threads, 14.47 seconds. No GPU, ensembling or screen-based parameter selection. Exact shared compact split: 1553 train / 500 calibration / 1021 reused development screen; fold 0 excluded.

Prior work already tested simple cosine kNN: mean of normalized pooled1152 descriptors across six views, k20/T.07, SigLIP score12.097024 and DINO11.131943. No full2304+geometry/PCA nearest-neighbor model or supervised prototype classifier found by repository search. This gate tests the former; no claim that all learned metrics/prototypes are exhausted.

Before fitting, protocol.json fixed full2304 mean/max/std, training-only feature standardization and randomized PCA128 (seed42, no whitening), selected geometry with train-only cleaning/imputation/scaling. Visual and geometry vectors individually normalized then concatenated with equal block weight. Neighbors contain train rows only. Four configurations k={10,40}, temperature={.07,.2}, with calibration-only thresholds and quality consistency. Calibration selected k40/T.2. Selection was persisted before screen evaluation. No later grid expansion.

| Model | Score | Quality AP | Weighted defect AP |
|---|---:|---:|---:|
| Full-feature kNN | 12.545805 | .666656 | .659384 |
| Simple kNN, reproduced exact IDs | 12.097024 | .615088 | .622272 |
| Neural metric BCE seed42 | 13.325875 | .740251 | .705231 |
| Neural metric BCE seed43 | 13.619748 | .752971 | .703513 |

Full kNN gains .448781 over simple kNN but loses .927007 against mean score of separate neural controls, paired500-bootstrap95% CI[-1.436369,-.419471]. Quality AP declines .079955. Both predeclared promotion criteria fail. The controls are compared as separate models; their probabilities are never blended.

Rare intersection AP improves to .105160 vs neural .032904/.037048, but open AP is .187250 vs .214701/.224545 and scale F1 falls to0. Overall hypothesis that neighborhood transfer improves the single-model score is not supported by this representation. Per-label F1/AP are saved in results.json. PCA retains57.77% training variance; this result does not rule out supervised metric learning, but does not justify a larger sweep or GPU promotion.

Saved candidate.npz/simple_knn.npz contain calibration/screen predictions and fitted decision rules; model.joblib contains fitted preprocessing, training neighbor bank and labels. Neural controls are immutable saved predictions from reports/single19_view_pool/zero; exact ID equality was asserted. Three tests pass via unittest discovery (two new plus existing kNN test). Initial unittest module naming and pytest commands were unsupported by environment; corrected discovery commands pass.
