# Semantic global views with component tokens

The fixed six-model experiment completed in **146.69 seconds**. Own-component images do not improve on the matched whole-object visual control after global DINO+SigLIP inputs are supplied. Reject this recipe for production promotion or a costly component-cache extension. The earlier positive DINO-only component result remains valid under its own protocol.

| Seed | Extra visual input | Score | Quality F1 | Weighted defect F1 | Raw quality AP |
|---:|---|---:|---:|---:|---:|
| 42 | Zero | 12.990041 | 0.662614 | 0.636390 | 0.704589 |
| 42 | Whole object | 13.427906 | 0.706625 | 0.636166 | 0.747738 |
| 42 | Own components | 13.046932 | 0.680412 | 0.624281 | 0.710703 |
| 43 | Zero | 13.005710 | 0.664234 | 0.636337 | 0.709555 |
| 43 | Whole object | 13.304133 | 0.691131 | 0.639282 | 0.718225 |
| 43 | Own components | 13.042166 | 0.668712 | 0.635505 | 0.698199 |

| Comparison | Seed42 score delta | Seed43 score delta |
|---|---:|---:|
| Part minus whole | −0.380974 | −0.261967 |
| Part minus zero | +0.056891 | +0.036455 |
| Whole minus zero | +0.437865 | +0.298423 |

Part minus whole loses both quality contribution (−0.262122/−0.224198) and defect contribution (−0.118852/−0.037769). Part minus zero is slightly positive only because quality gains offset negative defect contributions. Raw quality AP also falls relative to whole in both seeds. No seed, defect subset, or mixture was selected from these outcomes.

All arms use the same new eleven-output classifier: separate 3840-D global and 1536-D part projections, width128, one transformer context block, and common geometry/relations/masks. Six global views concatenate separately normalized frozen DINO and SigLIP descriptors. Nine extra vectors are either zero, visibility-weighted gray whole-object descriptors, or own-framed gray component descriptors. Zeroing does not remove slots or their metadata.

All arms within a seed share initialization, forty epoch orders and dropout RNG. Fixed training uses 1553 objects, batch64, AdamW5e-4 with weight decay .01, cosine40, sqrt positive weights clipped [.75,6], gradient clip5 and CPU4. All six saved checkpoint replays and raw1521 predictions precede calibration500 targets; all six v2 recipes and binaries precede screen1021 targets. The screen has research history and the two seeds share it.

The higher absolute scores compared with historical DINO-only heads change global features and projection architecture together. They do not isolate the effect of SigLIP and do not establish incremental value for stack7 or a leaderboard gain. No refit, test inference or submission was produced.

Execution recovery: r01 stopped before any fit because its training-ID hash used newline serialization while the historical scaler uses canonical compact JSON. [Failure evidence](failure_r01.json) and original source/config/log are retained. r02 verifies the same actual training IDs with the canonical hash function; it changes neither inputs nor training recipe and writes fresh outputs/models.

Independent completion [audit](independent_audit_r02/REPORT.md): **PASS**, all six raw prediction tensors replay exactly, with original CPU4/B64 context. Saved recipes, binaries, AP/F1/confusions and deltas replay; independently calculated NumPy per-label F1 is exact, with aggregate rounding differences at most 1.78e-15.

Conditional paired 95% intervals for part−whole are [−0.807665, +0.052678] / [−0.637531, +0.103667], and for part−zero [−0.413872, +0.546802] / [−0.455002, +0.549674]. All include zero. Whole−zero intervals are [+0.002835, +0.896419] / [−0.208860, +0.814819]. The rejection concerns lack of demonstrated incremental benefit, not proof of universal harm from component views.

Primary sources: [r02 results](output_r02/results.json), [r02 configuration](config_r02.json), [recovery card](RECOVERY_R02.json), [training provenance](output_r02/training_runs_before_calibration.json).
