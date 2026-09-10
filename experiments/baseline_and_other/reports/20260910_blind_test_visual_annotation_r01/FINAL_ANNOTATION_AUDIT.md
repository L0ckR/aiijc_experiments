# Independent final audit of visual annotations

2026-09-10. Post-unblinding audit of five selected control cases. No model run, submission change, label replacement or revision of primary annotations was performed. All files listed in `PRE_UNBLIND_FREEZE.json`, including A/B/C annotations, logs and rubric, still match their frozen SHA256 values. The observations below are explicitly post-unblinding interpretations, not new blinded answers.

## Decision

**The present annotations are unsuitable for automatic replacement of submission cells or direct use as hard pseudo-training targets.** They remain useful as a documented visual inspection queue and evidence about ambiguous class definitions. The controls reveal excessive defect calls, particularly open/simple, which propagate into false rejection of good quality. Some disagreements also reflect a real mismatch between the supplied textual rubric and the stored training labels; neither problem is solved by treating AI confidence or agreement as ground truth.

This conclusion uses the known training controls and inspected images only. It does not use leaderboard changes, infer hidden test labels or designate test objects to alter.

## Primary control sample and independent checks

`prepare.py` selects twelve shuffled quality-good training objects and twelve quality-low objects: one distinct low object for each of ten positive defect targets, then two additional low objects, with seed20260910. This is a deliberately balanced, defect-stratified diagnostic sample, not a representative test sample. Each of the24 controls has exactly **one** frozen primary reviewer; the twelve duplicated cases are test cases, so these control metrics are not three-reviewer consensus accuracy.

I independently recomputed the open, simple and quality counts from frozen annotations and mapping labels. They exactly reproduce [control_results.json](control_results.json):

| Target | Answered /24 | TP | FP | FN | TN | Null positive / negative |
|---|---:|---:|---:|---:|---:|---:|
| open |22|2|10|0|10|0 /2|
| simple |24|1|9|1|13|0 /0|
| quality |22|5|0|6|11|1 /1|

Positive precision on answered controls is2/12 for open and1/10 for simple. Quality precision is5/5, but this has only five positive calls; it is not evidence that an automatic good-only override is reliable. Six of the twelve known-good controls were rejected and one was unanswered: resolved good recall is5/12 when coverage is retained, or5/11 conditional on an answer. This is concrete over-rejection, not merely a high null rate. The sample is too small and selected to convert these fractions into expected leaderboard effects.

### Label and image alignment

Matched by exact `item_id`, **all11 labels for all24 controls agree** across:

- [data/train.csv](/home/lockr/projects/ai_challenge_main_stage/data/train.csv), columns without prefix;
- [data/AIC_data/train.csv](/home/lockr/projects/ai_challenge_main_stage/data/AIC_data/train.csv), corresponding `OUTPUT:` columns;
- `selection_mapping.json` control labels.

Both CSVs have unique item IDs. For each of the five cases below, the viewed `full_images/<review_id>.png` is byte-identical to `data/AIC_data/train/<UUID>.png`, and the source image SHA256 matches mapping. Thus neither a shifted CSV row, column-name conversion, nor the full-image copy explains these five disagreements. Agreement between two copies does not independently certify the semantic correctness of the original labels.

CSV hashes: `data/train.csv` = `49b200fc90b008416e2da2b688509266fa55d4e43b0b6a8c862bf348fdc47ac9`; `data/AIC_data/train.csv` = `19fa571f67a358aa1daa64f911f8974635756c57def74943caedc1dd2d62f4bd`.

## Five actually inspected full-image cases

All five full sheets were opened with `view_image` during this audit. The UUIDs below are known training IDs, not inferred test labels.

| Review ID / reviewer | Exact training UUID | Stored labels in both CSVs | Frozen AI difference | Viewed evidence |
|---|---|---|---|---|
| V0069 / C |59940879-bdf2-404e-9462-63279b14d6b8|All ten defects0; quality1|simple1; quality0|[Full sheet](/home/lockr/projects/ai_challenge_main_stage/data/manual_visual_review_20260910_r01/full_images/V0069.png)|
| V0144 / C |4a966ac2-d096-4a75-9121-458d87dddd29|All ten defects0; quality1|open1, simple1; quality0|[Full sheet](/home/lockr/projects/ai_challenge_main_stage/data/manual_visual_review_20260910_r01/full_images/V0144.png)|
| V0272 / B |ec37ad03-a35d-4b8b-b890-bd109812379f|All ten defects0; quality1|abstract1, open1, simple1; quality0|[Full sheet](/home/lockr/projects/ai_challenge_main_stage/data/manual_visual_review_20260910_r01/full_images/V0272.png)|
| V0315 / C |cd405a11-7f1e-42fa-a256-4f91ceb6e8c0|All ten defects0; quality1|abstract1, simple1; quality0|[Full sheet](/home/lockr/projects/ai_challenge_main_stage/data/manual_visual_review_20260910_r01/full_images/V0315.png)|
| V0086 / B |be630ec4-be49-47c4-8442-f80fb19d7328|abstract1; other nine defects0; quality0|Additional open1, simple1|[Full sheet](/home/lockr/projects/ai_challenge_main_stage/data/manual_visual_review_20260910_r01/full_images/V0086.png)|

**V0069 — overextension of simple, including my own primary call.** The mechanical decorative object has tubes, collars, wheels, bolts, variable depth and a substantial side profile. A flat closed back does not make its detailed front a geometric primitive or a uniformly extruded image. The original note correctly observed the back but overweighted it in the target decision. The stored good label is compatible with a narrower, object-level interpretation of simple; this case does not establish a bad source label.

**V0144 — a thin component was promoted to a whole-object defect.** The butterfly has volumetric body segments, legs and antennae, plus thin decorative wings. The wings disappear edge-on, which is expected for thin geometry; that alone does not prove missing surfaces or a broken/open mesh. The original open1 is stronger than the raster evidence permits. Likewise, applying simple to the whole object solely because the wings are planar is overbroad. This is a boundary case for the wording about flat objects, not decisive evidence that the dataset is wrong. Without geometry, a cautious open uncertainty is more defensible than a confident global topology claim.

**V0272 — functional shell and decorative text were over-penalized.** The phone case has rounded side walls, thickness, camera opening and button cutouts. Its cavity is intentional. The rubric explicitly warns about thin shells and text belonging to ordinary objects, yet the primary answer assigns open/simple/abstract together. This is a clear case where the reviewers applied general triggers more strongly than the rubric's own exceptions. The all-zero stored label is plausible for a finished functional case, even though the supplied broad definition of open leaves some semantic ambiguity.

**V0315 — the strongest literal rubric/data contradiction in this bounded set.** The full image is explicitly the extruded `COLOBOT Gold Edition` logo, with decorative circular letters, thickness and a support strip. The rubric lists3D inscriptions for abstract and extruded logos for simple. The stored labels nonetheless give abstract0, simple0 and quality1, identically in both CSVs. This is an observed incompatibility with a literal universal reading of the supplied rules. It does not reveal whether the cause is an omitted dataset exception, historical annotation variation or a source-label error. It cannot honestly be explained away as image/CSV alignment.

**V0086 — two distinct issues coexist.** The SUPPORTER badge has visible extrusion depth, side walls, closed front/back regions and intended cutouts. Its open1 is not justified merely by being a badge: a cutout is not proof of missing volume. Its simple1, however, follows the literal extruded-logo wording while the dataset records simple0. The dataset marks this logo abstract1, whereas V0315 is abstract0. Their different stored treatment strengthens the need for semantic clarification; it does not justify silently correcting either record or extending a discovered exception to test labels.

## What this establishes and what it does not

The main operational failure is **overbroad visual triggers**: thin→open, flat back→simple, and text on a functional object→abstract. The strict derived-quality rule then turns any such extra defect into quality0. Its implementation is internally consistent; it amplifies upstream annotation errors rather than demonstrating a separate quality-calculation bug.

The logo examples additionally show that the literal rubric does not reproduce every stored label. Matching stored labels and applying an idealized user definition are therefore not currently interchangeable objectives. These are observed semantic conflicts, not proof that all disputed dataset labels are wrong. The five examples were chosen after seeing errors; they diagnose mechanisms but are not a new accuracy estimate.

No label-class reliability is rescued by high overall agreement or the absence of a few control false positives in other targets: several classes have only one or two positive controls, and artifacts has no resolved true-positive example. The controls also do not validate a three-agent consensus method because each control was reviewed once.

Keep this run as immutable primary visual observations plus this audit. Before any later learning or override use, the smallest useful step is to adjudicate the explicit object-versus-component and logo exceptions using these named training examples, then assess that fixed interpretation on fresh blinded known-label cases. Do not retune on these24 controls and report the revised answers as independent success. For the present task, **no automatic submission edits and no hard pseudo-label injection are supported**; the inspectable annotations and unresolved cases remain valuable output.
