# One bounded SupCon frozen-head contrast

Design review only: no labels read, no training, no new metrics or code modifications. Primary references checked2026-09-10.

## What exists versus what would be new

| Existing evidence | Consequence |
|---|---|
| `experiments/baseline_and_other/reports/20260910_augmentation_coverage_review_r01/REVIEW.md` inventories MixUp, feature dropout, view removal, weighting, adversarial perturbations and reflections. Feature MixUp results13.782449→13.490879 /13.760507→13.723811; DINO MixUp mixed+.100607/−.158754. | Do not rename these as contrastive learning or vary their settings here. |
| `experiments/ensembles/reports/20260907_paired_siglip_quality_screen_r01/results.json`: quality semantic pair-ranking increased score+.046594/+.040891 versus BCE, but quality AP fell versus both BCE/random-pair controls. | Ranking scalar quality outputs is already tried. Proposed SupCon instead shapes a normalized shared representation using full defect profiles. |
| Current `scripts/train_pointnext_local_head_r01.py`, configuration in `experiments/dino/reports/20260910_pointnext_local_head_r01/config.json`:40epochs,B64,width256,AdamW.0005/WD.01,cosineTmax40,seeds42/43,40×25=1000updates. | Reuse its zero-arm image+geometry baseline and preprocessing, not PointNeXt inputs or local/mean treatment. |
| `src/pointnext_local_residual_head.py:_base_prehit` returns512-D global prefix after both existing dropout layers and before global_head[5], plus11 label-attention logits. Frozen input is six3840-D concatenated DINO1536+SigLIP2304 view descriptors plus766geometry. | An actual shared differentiable hidden representation is available. SupCon must backpropagate through it; contrastive loss on detached cached vectors would not train the head. |

## Single recommended fixed experiment

Four fits total: seeds42/43 × two arms. The only loss difference is coefficient0 versus0.1 on the same SupCon computation. Both initialize the same base and512→128 linear projection, reset RNG identically, use the same saved training orders and exactly two stochastic head forwards per batch. No view/image/mesh augmentation. Dropout masks differ between forward1/2, but corresponding forward masks match between arms at initialization. No reseeding between the two forwards.

For each view of an object, logits are exactly the existing zero-arm `global_head[5](prefix)+local_logits`; the projection branch reads that512-D prefix and L2-normalizes its128-D output. Classification remains one11-output model. Both arms compute projection/SupCon, avoiding RNG or execution-path differences; objective is `(BCE(logits1,y)+BCE(logits2,y))/2 + lambda*SupCon(z)` with lambda0/.1. BCE uses the same train-only sqrt negative/positive ratio clipped[.75,6] as current zero baseline. Clip full model gradient norm5, identical optimizer/scheduler, fixed finalepoch40; no warm start or early stopping.

Use all2B embeddings as anchors and contrasts, temperature=base_temperature=.07. Exclude ONLY the exact same embedding on the diagonal; the other dropout realization of the same object remains positive. Positive mask: identical10-bit defect profile AND identical quality bit (equivalently exact11-bit target agreement). Root has already verified on8964 that quality==1 iff all10defects are zero, without exceptions; therefore exact11 and exact10 masks are mathematically equivalent on these data. Add a train-only assertion of that established rule. No contradictory-label problem is claimed, and no measurement-dependent mask switch is proposed. In particular, all genuinely good all-zero-defect profiles remain positives, while heterogeneous bad profiles are not collapsed into one class. Do not use learned similarity thresholds, cross-batch memory or pair oversampling. All remaining non-self samples are negatives in the standard SupCon denominator.

Use numerically stable logsumexp with self-masking; average each anchor's log-probabilities over its positives, then anchors. Every anchor has at least its other dropout forward as positive, including rare profiles and final17-object batch. Projection features are never detached. Add tiny tests for diagonal exclusion, same-object counterpart positive, exact profile/quality mask, finite two-object loss and nonzero gradient reaching the shared512-D hidden. Record train-only fraction of cross-object positives/profile frequencies descriptively; do not tune batch size or mask from those diagnostics.

## Fixed data and evaluation

Use exactly the current point-head zero preprocessing and manifest: `experiments/siglip/reports/siglip_quality_rank_control/manifest.json`,1553train/500calibration/1021screen; DINO `data/dinov2_b336/train.npy` and SigLIP `data/siglip2_so400m384/train.npy`, aligned through their train_ids.csv files. Fullgeometry schema and train-only cleaner/median/mean/std must replay current zero head inputs. No3074global-fitted scaler. Input source hashes must be pinned in a new run before fitting.

Use one deterministic eval forward with dropout off; projection unused. Save all four final models/raw1521 predictions and perform saved-model reload parity before opening screen labels. Fit existing cal_v2 recipes on500 only per model; record full score, all11 raw/reconciled AP and F1, quality/defect contributions, and paired confidence intervals. The mandatory comparator is the new two-forward BCE control. Historical one-forward zero is context, not the matched comparator. Keep all four outcomes; no per-label expert selection or submission from this study.

## Resources and interpretation limits

CPU4threads,2seeds×2arms×1000updates. The completed six-arm PointNeXt run took217.413s total; dropping the point branch while doubling base forwards suggests a few CPU minutes, but this is an estimate, not a timing guarantee. SupCon adds a128×128 similarity matrix atB64 and a small projection; no GPU/new cache/download required. Predeclare300s budget and record partial failure if exceeded, without reducing epochs to manufacture a result.

This is **joint supervised-contrastive regularization of a frozen-feature classifier**, not a replication of Khosla's end-to-end image-augmentation pretraining followed by linear evaluation. Dropout is a stochastic head perturbation, not new geometric evidence. Exact target profiles can be sparse; many negatives differ by only one defect and may share useful factors, so repulsion can damage multilabel transfer. Good shapes remain semantically diverse despite shared task labels. These are reasons to test once with a matched control, not evidence of expected improvement or a route guaranteed to score19. No alternative hyperparameter grid is recommended here.

## Primary sources

- [Khosla et al., Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362): normalized embedding positives from supervised classes; distinction from scalar ranking. Our frozen/dropout/joint-loss design is an adaptation.
- [Author-associated PyTorch implementation](https://github.com/HobbitLong/SupContrast), with [SupConLoss source](https://github.com/HobbitLong/SupContrast/blob/master/losses.py): accepts `[batch,n_views,...]` and a pair mask, supports all-view anchors, excludes self pairs; default temperature/base_temperature.07. It does not establish the efficacy of our exact multilabel profile mask or coefficient.1.
