# Cross-fold visual neighborhoods of stack7 errors

Frozen per-view SigLIP and DINO vectors were normalized, averaged, normalized per encoder and equally concatenated. Each object's ten neighbors exclude its original outer fold. No model was fitted.

| group | rows | good_rows | quality_fp | quality_fn | false_good_rate_among_bad | missed_good_rate_among_good |
| --- | --- | --- | --- | --- | --- | --- |
| all | 8964 | 1372 | 467 | 334 | 0.06151211801896733 | 0.2434402332361516 |
| all_neighbors_agree_with_quality | 4542 | 11 | 20 | 0 | 0.004414036636504083 | 0.0 |
| mixed_quality_neighbors | 4355 | 1296 | 445 | 281 | 0.14547237659365805 | 0.21682098765432098 |
| all_neighbors_disagree_with_quality | 67 | 65 | 2 | 53 | 1.0 | 0.8153846153846154 |

The strata use true labels for description and have sharply different good/bad prevalence. Their raw error rates must not be interpreted as causal effects, deployable rules or annotation-noise estimates.

| target | positive_rows | nearest_label_disagreement | neighbor_label_frequency_auroc | neighbor_label_frequency_ap |
| --- | --- | --- | --- | --- |
| OUTPUT:abstract | 1194 | 0.11278447121820616 | 0.9033858158230018 | 0.6379123460751998 |
| OUTPUT:artifacts | 435 | 0.08009817045961624 | 0.7567451413231125 | 0.1735754975085036 |
| OUTPUT:intersection | 107 | 0.021976796073181617 | 0.5529028731696456 | 0.015516684878495267 |
| OUTPUT:lowpoly | 1107 | 0.15149486836233825 | 0.8405490348654281 | 0.47145827131222523 |
| OUTPUT:noisy | 2549 | 0.14825970548862116 | 0.9311560445662521 | 0.8484281948667682 |
| OUTPUT:open | 544 | 0.09214636323070058 | 0.6909857700503004 | 0.14761276417436497 |
| OUTPUT:partial | 376 | 0.05555555555555555 | 0.8811260331090389 | 0.4510901453729769 |
| OUTPUT:scale | 107 | 0.01929941990182954 | 0.7407573501713096 | 0.07796352177870398 |
| OUTPUT:set | 936 | 0.12159750111557341 | 0.8237315895434356 | 0.4206092733161779 |
| OUTPUT:simple | 1929 | 0.17269076305220885 | 0.9098942818308664 | 0.7288794913933611 |
| OUTPUT:quality | 1372 | 0.16231593038821954 | 0.8795975873790733 | 0.5510003614235478 |

| minimum_similarity | directed_rows | different_quality_rows | different_any_label_rows |
| --- | --- | --- | --- |
| 0.9 | 2307 | 214 | 1245 |
| 0.95 | 468 | 6 | 239 |
| 0.98 | 45 | 2 | 34 |
| 0.995 | 6 | 0 | 4 |

Mean-descriptor similarity is not identity of images or meshes. Even an almost identical descriptor with conflicting labels can arise from pooling away local information. Selected raw render pairs need direct inspection.

Computation completed in 11.40 seconds. The initial script saved all primary JSON/CSV/NPZ results before Markdown rendering failed because optional tabulate was absent. This script only renders those saved results; no metrics or neighborhoods were recomputed.
