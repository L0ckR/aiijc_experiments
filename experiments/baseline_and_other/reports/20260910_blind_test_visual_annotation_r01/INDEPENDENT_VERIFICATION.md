# Independent post-unblind verification

**Artifact integrity: PASS.** Every annotation, review log, rubric, and assignment still matches `PRE_UNBLIND_FREEZE.json`. The independent replay recovered 364 mapped review IDs: 340 unique selected test items and 24 train controls. The assignments contain exactly 12 twice-reviewed test IDs and no other duplication. The 340-item test union includes all six earlier quality-flip items. All annotation evidence paths exist and were present in each reviewer's log: 95 unique montage pages and 16 full sheets (A: 32+6, B: 32+0, C: 31+10).

Consensus was independently rebuilt from the three primary annotation files. It matches `ai_visual_annotations.json` exactly, including recomputed quality. Among the selected 340 test items, visual consensus quality is 0 for **280**, 1 for **40**, and null for **20**. These are descriptive judgments on a disagreement-enriched sample, not hidden labels and not prevalence estimates for all 669 rows. For the six previous 0→1 model changes, old prediction versus manual consensus is `old0/manual0` for 4 and `old0/manual1` for 2; this is visual review only and does not establish test truth.

`ai_visual_annotations.csv` matches JSON cell by cell. Every null is an empty CSV cell; none is coerced to zero. `queue_all669.csv` has 669 unique canonical rows, exactly 340 reviewed and 329 unreviewed, and no unseen item receives a visual annotation. Its legacy probability minimum/maximum spans both sources **and all 11 targets** for each row. It is a finite global data range, not a same-target expert-disagreement statistic. Therefore the executed `REVIEW.html` disagreement display is not valid for that purpose; this does not affect selection or the frozen annotations. Use the later `review_queue_v2.csv` and `REVIEW_V2.html` for the corrected same-target flag.

The 24 control confusion tables were recomputed directly from unblinded mapping truth and primary consensus, with plain label names and strict derived quality, and match `control_results.json`. Quality has 22/24 answered: TP=5, FP=0, FN=6, TN=11, plus one null-positive and one null-negative. The small, selected control set shows material false negatives for quality and poor specificity for visually ambiguous `open` (10 FP) and `simple` (9 FP); it does not support treating visual annotations as official test labels.

## Duplicate-pair agreement

Each row counts the 12 reviewer pairs. “Equal” requires both reviewers to give the same binary value; null agreements are reported separately.

| Label | Both defined equal | Defined 0 vs 1 | Null vs binary | Both null |
|---|---:|---:|---:|---:|
| abstract | 9 | 2 | 1 | 0 |
| artifacts | 9 | 0 | 3 | 0 |
| intersection | 12 | 0 | 0 | 0 |
| lowpoly | 10 | 2 | 0 | 0 |
| noisy | 10 | 1 | 1 | 0 |
| open | 7 | 3 | 2 | 0 |
| partial | 10 | 2 | 0 | 0 |
| scale | 12 | 0 | 0 | 0 |
| set | 9 | 3 | 0 | 0 |
| simple | 9 | 2 | 1 | 0 |
| quality | 9 | 3 | 0 | 0 |
| **All 132 fields** | **106** | **18** | **8** | **0** |

The prior 80.30% figure is 106/132 exact agreements. Here it contains no both-null cases, but it still measures consistency on only 12 selected duplicates, not correctness. Open, set, and quality show the largest direct binary disagreement.

The machine-readable replay, all source hashes, per-label control counts, and duplicate categories are in `INDEPENDENT_VERIFICATION.json`.
