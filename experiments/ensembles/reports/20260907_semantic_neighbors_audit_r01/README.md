# Semantic neighborhoods: current fold0 baseline

**Completed CPU diagnostic; GO for a tightly controlled incremental feature test, not for an NN replacement, automatic relabeling or a claimed score gain.** Main results use `20260907_current_full_stacking_fold0_r01/predictions.npz`, both `baseline_s42` and `baseline_s43`, with exact IDs and all target labels asserted. `current_results.json` is primary. `results.json` and original query CSVs retain the old SigLIP metric baseline as supplemental evidence only.

8964 raw frozen caches, six-view arithmetic mean **before** L2 normalization, exact cosine search. All 3003 fold0 queries use only 5961 fold1/2 reference objects. Labels never enter neighbor selection. k=1/5/15 were specified before inspection; k=5 tables below summarize, all k remain in JSON. Stable sorting resolves ties by cache order. Two CPU threads, no model fitting/GPU. Search plus cache hashing took 5.620 s, peak RSS 588.70 MiB (successful full reproduction). Current-baseline regrouping reuses saved neighbors.

## Measured predictive signal

Quality positive prevalence: query 15.218%, reference 15.350%. Fraction of good labels among five neighbors predicts query quality with SigLIP AUROC **.8432**, AP **.4946**; DINO **.8300/.4571**. This is meaningful label-locality, not a validated improvement over the baseline.

An inference-available error score is `1 - good_fraction` when baseline predicts good, otherwise `good_fraction`. It uses no query truth.

| Encoder | Seed | Error AUROC | Error AP | Error prevalence | AUROC within predicted-good | AUROC within predicted-bad |
|---|---:|---:|---:|---:|---:|---:|
| SigLIP | 42 | .8024 | .2767 | .0942 | .6040 | .7653 |
| SigLIP | 43 | .8329 | .3190 | .0909 | .6152 | .7262 |
| DINO | 42 | .7863 | .2632 | .0942 | .6009 | .7390 |
| DINO | 43 | .8194 | .3049 | .0909 | .6066 | .6903 |

The within-predicted-class scores are critical: the larger pooled AUC partly reflects which class baseline predicts. No baseline probability-adjusted incremental model was fitted, so incremental utility beyond baseline confidence is unproven. AUROC for error conditional on true quality (posthoc diagnostic) is .831–.860 for bad and .741–.766 for good across encoders/seeds.

## Error groups

`agreement` below means the **mean fraction of neighbors carrying the query's true quality label**. It is neither majority-vote accuracy nor an inference-time feature (query truth is required). Good rows therefore report fraction-good directly; bad rows report fraction-bad.

| Group | Count s42/s43 | SigLIP agreement s42/s43 | DINO agreement s42/s43 |
|---|---:|---:|---:|
| Quality FP | 136 / 192 | .5971 / .6385 | .6132 / .6490 |
| Quality TN | 2410 / 2354 | .9307 / .9353 | .9222 / .9266 |
| Quality FN | 147 / 81 | .2653 / .2198 | .2476 / .1975 |
| Quality TP | 310 / 376 | .5045 / .4723 | .4813 / .4511 |
| Lowpoly-positive quality error | 45 / 58 | .5511 / .5966 | .5689 / .6069 |
| Lowpoly-positive quality correct | 324 / 311 | .8667 / .8714 | .8222 / .8257 |
| Simple-positive quality error | 38 / 56 | .6053 / .6321 | .6737 / .7143 |
| Simple-positive quality correct | 605 / 587 | .9193 / .9264 | .9445 / .9489 |

Good false negatives are strongly surrounded by bad labels in both embeddings. Quality false positives occupy much more mixed neighborhoods than correct bad examples, including lowpoly/simple strata. Thus semantic labels have signal, but indiscriminate neighborhood smoothing can reinforce precisely the missed-good cases. A concrete revised experiment would add train-only good fraction and baseline disagreement to a fixed crossfit quality residual head, compare with baseline-confidence-only under identical outer folds, and explicitly monitor goodFN and lowpoly/simple FP. Treat k choice as inner-fold tuning only. A second, more demanding route is relative local geometry within semantic neighbors (curvature smoothness / flatness / facet structure); these numbers motivate it but do not test it.

## Visual evidence and earlier duplicate work

492 SigLIP and 502 DINO queries have a nearest reference with different quality. These are not duplicate counts. Previous `reports/single19_near_duplicate_audit/README.md` checked 1553 compact-fold2 objects using mean corresponding-view cosine plus minimum-view/geometry guards: no edges even at loose .98/.95 cutoffs. This run uses different mean-then-normalize embeddings, crossfold references and semantic neighborhoods; cosine thresholds are not comparable.

Six original PNGs (three pairs) were actually viewed; details/hashes in `visual_review.json`. Selection was the highest-cosine disagreements within **old** baseline FP/FN, not random or current-seed selection. The strongest shared pair is good `c9ccc90f-8e8c-48af-bd62-9c1ca1252694` versus lowpoly `688d3a6e-0303-4a05-b31c-117be42493cf`, cosine .98615 SigLIP / .99038 DINO: both name trophies on plinths, different text/glyph geometry. Other pairs show distinct rectangular enclosures and distinct tracked military vehicles. Semantic/template proximity is directly visible; identical quality, annotation error and duplicate identity are **not established**. The name-trophy pair deserves detailed raw-geometry review against user definitions before any label conclusion.

## Reproduce and limits

Run commands in `command.txt` from repository root. `audit.py` computes neighbors and old supplemental groups; `current_audit.py` performs current-baseline grouping, source/alignment/fold assertions and AUROC/AP; `finalize.py` writes tables/card. Raw cache hashes live in supplemental results; current baseline hash is in primary results, current script hashes in card. Neighbor NPZ IDs are fixed Unicode, loadable without pickle.

This is exploratory analysis of repeatedly inspected fold0, not independent OOF improvement. Seeds reuse the same neighbor graph and are not independent replicates. No bootstrap interval, learned gate, threshold selection, challenge-score gain or >19 feasibility bound is claimed. No central registry/docs or active jobs changed. Per-object CSVs, neighbor NPZs, `group_summary.csv`, primary/supplemental results and visual provenance are retained for reproducible follow-up.
