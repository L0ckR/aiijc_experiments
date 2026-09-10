# What the known controls reveal about annotation conventions and model errors

2026-09-10. Independent adversarial interpretation after unblinding. Primary A/B/C answers remain frozen. No hidden test truth, contest score, new model fit, threshold search or train-label correction was used.

## Main finding

There is useful complementarity in the actual examples, but neither the visual annotator nor Stack7 supplies a dependable replacement rule. Some visual decisions reject good objects through overly literal open/simple triggers. Some OOF model decisions reject good objects despite coherent geometry, including two cases where all seven individual experts also reject quality. A third category is a genuine conflict between literal rubric wording and stored labels, especially for logos. These categories must remain separate.

The existing24 controls are balanced12 good/12 low and selected partly by positive defect targets. They are a retrospective diagnostic, not a representative sample or fresh model validation. Each control has one primary AI annotation. The seven producers share data and components; unanimous votes are not seven independent witnesses to ground truth.

The completed canonical [cases.json](cases.json) and [summary.json](summary.json) give the following matched counts. A manual unknown remains separate regardless of the Stack7 decision:

| Target | Both correct | Manual correct / Stack7 wrong | Manual wrong / Stack7 correct | Both wrong | Manual unknown |
|---|---:|---:|---:|---:|---:|
| quality |11|5|5|1|2|
| open |10|2|9|1|2|
| simple |13|1|9|1|0|
| noisy |19|2|2|0|1|
| All264 case-target judgments |197|18|34|8|7|

Thus visual quality review rescues five particular Stack7 errors but loses five other cases that Stack7 gets right. Across targets it introduces34 errors where Stack7 was correct while correcting18 Stack7 errors. Those are diagnostic counts, not a contest metric, and targets are not independent observations. They support investigating selective semantic help, not wholesale replacement or a claim of net model improvement.

## Independently checked evidence

[ADVERSARIAL_JOIN_AUDIT.json](ADVERSARIAL_JOIN_AUDIT.json) records nine exact-ID joins between the original nested Stack7 evaluation and the seven-source error-overlap archive. For those cases, all11 labels match `data/train.csv`, outer folds agree, and the two saved Stack7 binary arrays agree. It also records five additional full control sheets actually opened during this analysis: V0128, V0101, V0167, V0203 and V0218. Their bytes match the original UUID-named training PNGs and mapping hashes. All primary freeze hashes remain unchanged.

After the canonical comparison completed, I also checked those same nine records against its cases.json: UUIDs, outer folds, every Stack7 binary value, every stored Stack7 probability and all11 expert-positive vote counts match exactly. Canonical cases SHA256 is `066651f260ad8315ce093c2112787fc3294ddff458a2730b5d51972f9faf3ccf`.

Primary arrays are [nested evaluation predictions](/home/lockr/projects/ai_challenge_main_stage/experiments/ensembles/reports/20260908_nested_seven_producers_r02/evaluation/predictions.npz) and [seven-source predictions](/home/lockr/projects/ai_challenge_main_stage/experiments/baseline_and_other/reports/20260910_seven_source_error_overlap_r01/output/predictions.npz). Votes below use the existing individually block-v2 calibrated decisions. They are not obtained by thresholding source raw probabilities at0.5. The Stack7 probability field is reported as a stored score, not a calibrated certainty or a universal0.5 decision rule.

## Concrete cases where visual review adds something

| Control / UUID | Stored truth and frozen manual quality | Stack7 decision | Individual votes | Observation from actual images |
|---|---|---|---|---|
| V0126 /8ae74414-c469-48dd-b797-4729fd08ba93|good /good|quality0; set1|5/7 set1;3/7 quality1|A connected multi-level candle holder. The many candles belong to one functional object. Its primary visual review avoided treating multiplicity alone as set.|
| V0167 /9f6db02a-42b4-4812-98ec-faf1461efcd8|good /good|quality0; lowpoly1, simple1|5/7 lowpoly1;5/7 simple1;0/7 quality1|A functional mechanical bracket with a cylindrical bore and a hexagonal opening. Planar faces and openings have plausible engineering purpose; simple-looking geometry is not automatically a defect.|
| V0203 /0c88eafc-97d1-4d7f-b1d5-6468a5b101c5|good /good|quality0; noisy1, stored noisy score0.941014|7/7 noisy1;0/7 quality1|A coherent human scan: fine hair/chest/shorts relief and a small irregular ground patch, without the obvious large fragmentation seen in damaged scans.|
| V0218 /4110c88d-02e8-4031-9d09-dc936072685f|good /good|quality0; noisy1, stored noisy score0.833595|6/7 noisy1;4/7 quality1|A numbered cube with regular carved wood-grain relief and reinforced edges. Patterned material detail is visually distinguishable from chaotic mesh damage.|

These are actual errors relative to the stored targets. The images support candidate explanations: confusing functional simplicity with deficient geometry, multiplicity with set, or fine/regular surface detail with destructive noise. They do **not** establish which pixels or features caused a model output. In particular, V0203 does not prove that every scan should be accepted; it shows that this dataset accepts at least this coherent scan despite fine surface texture.

Newly viewed evidence: [V0167](/home/lockr/projects/ai_challenge_main_stage/data/manual_visual_review_20260910_r01/full_images/V0167.png), [V0203](/home/lockr/projects/ai_challenge_main_stage/data/manual_visual_review_20260910_r01/full_images/V0203.png), [V0218](/home/lockr/projects/ai_challenge_main_stage/data/manual_visual_review_20260910_r01/full_images/V0218.png). V0126 was directly reviewed in the original C assignment, page011; it was not newly reopened during this follow-up.

## Where visual review instead overruled a correct model

The [previous five-case audit](../FINAL_ANNOTATION_AUDIT.md) is strengthened by the OOF comparison:

- **V0069, detailed mechanical relief:** original quality1, Stack7 quality1,7/7 experts quality1; manual quality0 solely from simple1. A flat closed back was over-weighted despite substantial front-side depth and detail.
- **V0144, butterfly:** original and Stack7 quality1; manual open1/simple1. Thin wings do not make the volumetric body and legs a flat object, nor does an edge-on wing establish missing topology. Only3/7 experts predict good, so the correct Stack7 answer is not merely a majority vote.
- **V0272, phone case:** original and Stack7 quality1; manual abstract1/open1/simple1. The functional cavity, wall thickness, camera/button cutouts and decorative text should not automatically become three defects. All seven experts vote open0, while simple votes split4/7 positive.

This is a real reason not to hard-inject the current visual annotations: a successful model convention is sometimes more specific than a literal verbal trigger. It does not imply that every learned convention is correct.

## Where stored labels and the literal rubric remain in tension

**V0315, COLOBOT Gold Edition** (`cd405a11-7f1e-42fa-a256-4f91ceb6e8c0`) is an explicit extruded logo, yet all stored defects are0 and quality is1. Manual review gives abstract/simple and rejects quality; Stack7 gives abstract/set and rejects quality;6/7 experts reject quality,5/7 call abstract. Their agreement supports that the appearance really resembles the stated abstract trigger, but cannot prove the source label is wrong. It also does not justify Stack7's additional set call. This remains a concrete semantic discrepancy, not a recovered test answer.

Compare the already inspected SUPPORTER logo **V0086** (`be630ec4-be49-47c4-8442-f80fb19d7328`): stored abstract1 but simple0/open0. Compare [V0101](/home/lockr/projects/ai_challenge_main_stage/data/manual_visual_review_20260910_r01/full_images/V0101.png) (`dd68485b-5e7b-4d04-bcb4-952024195845`): a decorative2020 cutout frame, stored simple1 but abstract0/open0. These examples do not support one universal rule that every visible inscription is abstract or every extruded image is simple. Plausible omitted exceptions or inconsistent historical annotation remain hypotheses requiring adjudication.

**V0128** (`e84e43a3-ea9e-427b-9f33-7c913fb3a4e0`) exposes an additional distinction. Stored labels are open1/simple1/quality0. Manual quality0 matches. Stack7 calls simple1 but quality1 and misses open; all seven experts vote open0. The [actual full image](/home/lockr/projects/ai_challenge_main_stage/data/manual_visual_review_20260910_r01/full_images/V0128.png) is a thin battery-labelled panel with visible thickness and apparent front/back surfaces; it does not independently prove open topology. Manual quality correctness here should not be advertised as successful geometric diagnosis of open. It can follow from the manual rule that any defect forces quality0.

Stack7's simultaneous simple1/quality1 is allowed by the existing separately calibrated quality procedure. It is not a new export bug. Therefore manual derived quality and learned calibrated quality are different decision rules; agreement on quality alone does not establish agreement on defects or reasoning.

## One bounded fresh-blind calibration check

Use the planned personal root review of **24 fresh controls**, excluding the original24, with the interpretation guide fixed before images are opened. Keep12 known-good and12 known-low examples; if selection is not already fixed, focus the low set on distinct positive open/simple/noisy examples, four per group with overlap handled explicitly. Preserve the actual sampling rule rather than changing the sample after viewing. Root receives opaque IDs and renders, with targets and OOF predictions hidden until all answers are frozen.

The guide should state the narrow lessons rather than retrofitting labels: inspect the whole object and component purpose; distinguish a functional cavity from evidence of missing geometry; require irregular mesh disruption rather than regular material detail for noisy; and leave documented logo exceptions uncertain instead of claiming a complete recovered rule. Do not convert the COLOBOT discrepancy into a blanket exception for every logo.

After freeze, compare the new annotations and fixed existing nested OOF Stack7 on the same IDs. Report open/simple false positives, noisy false negatives, true positives for each targeted class, known-good rejection and null coverage, plus manual-correct/model-wrong and the reverse. The current controls had10 open false positives and9 simple false positives, but also only2 positive open and2 positive simple targets; noise had missed/unknown positives. A refinement must avoid merely replacing positive errors with silence or indiscriminate negatives.

This small check assesses whether the clarified conventions remain useful on unseen examples. Comparing its fractions with the old24 alone cannot causally isolate a rubric effect because the samples differ. It is not a new contest score, independent full model validation, a reason to revise historical labels, or authorization to use test pseudo-labels as truth.
