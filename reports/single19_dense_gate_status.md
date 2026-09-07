# Dense spatial gate — implementation and running pipeline

Research proposal implemented with **two fixed seeds42/43** per current task
instruction,8epochs each, zero-spatial vs dense, global branch retained.
Earlier research proposal's3seed promotion rule is not the launched protocol.

Code: src/single19_dense.py; scripts/single19_dense_extract.py;
scripts/single19_dense_train.py; tests/test_single19_dense.py.

One frozen SigLIP2 encoder, exact local offline snapshot
5269a45a3c4b03a8efae511eac9bcacdf4bf55e9. Spatial64tokens/view are
foreground-weighted8x8 area pools of576patches. Occupancy from raw normal RGB
before normalization. Full frame retained, no cropping. Original2304-dimensional
six-view descriptors are copied **bit-identically** from existing cache,
including pretrained attention-pooling1152D and mean-patch1152D halves.

One learned classifier contains unchanged FrozenViewHead global branch and
11label-query spatial branch. Zero control sets spatial values AND occupancy
to0; only sample-independent null token remains in that branch. Same shapes,
parameter count, initialization, optimization, random seed and fixed8epochs.
Geometric preprocessing fit only train; thresholds/quality rule only calibration.
Exact historical3074 train/cal/screen IDs, fold0 excluded. Smoke cache rejected.

Validation:5CPU unit-tests PASS (raster pooling, weighted/empty pooling,
prefix/no-prefix global pooling, zero-control invariance and gradients,
duplicate/missing/overlapping IDs). Additional actual-width CPU8step smoke
batch32:1.83seconds and finite gradients. Independent agent reviewed extraction
and training, no blocker; strict shape and row checks added per feedback.

Real GPU extraction smoke32 objects:14.91seconds, allocated peak896,323,072B
(0.835GiB), reserved931,135,488B (0.867GiB), per-process hard cap2.5GiB.
Approximate extraction ETA24minutes under two concurrent fine-tunes;
500objects completed in228.59seconds with unchanged memory peak. Cache disk
~2.61GiB, CPU head estimate6–10minutes total. Encoder runs half weights;
recomputed global descriptor drift cosine>=.999976 exists, but copied globals
are exactly original so it does not perturb strong global baseline.

Pipeline session9333, extraction PID400914. It runs extractor then, only on
successful exit0, starts CPU matched training automatically. Both stages use
at most3CPU threads. Logs reports/single19_dense_extract.log and
reports/single19_dense_gate.log. Cache data/single19_dense_screen;
future results reports/single19_dense_gate/results.json. Completion requires
that results JSON contain4 runs with smoke_only=false. No final gate score
exists yet at this status snapshot; no claim of >19.

## Completed original gate

All3074 rows extracted in1414.52s; peak remained0.835GiB. Four CPU head runs
completed in381.90s, each fixed8epochs, smoke_only=false.

|Seed|Zero-spatial|Dense|Delta|Quality AP delta|Conditional bootstrap95%|
|---|---:|---:|---:|---:|---|
|42|13.208548|13.406006|+0.197458|+0.008506|[-0.064229,+0.463714]|
|43|13.391657|13.698037|+0.306380|+0.005400|[+0.088576,+0.566317]|

Mean improvement+0.251919. Both quality and weighted-defect F1 improve in both
seeds; new branch's spatial signal therefore merits a confirmation. The paired
bootstrap holds calibration predictions/thresholds fixed and resamples the
reused screen, not an independent uncertainty guarantee. More detail in
reports/single19_dense_gate/paired_audit.json.

Both matched arms used batch32 for bounded CPU dense memory, whereas the
historical pooled-only baseline used64. This does not invalidate the matched
zero-vs-dense comparison, but the zero control is weaker than historical
13.625639/13.546130. Candidate absolute scores are13.4–13.7, far from19;
do not promote directly to a costly GPU run. Suggested next confirmation is
one predeclared batch64/strong-baseline matched check with the existing cache,
then expanded or another split if that succeeds; no spatial-query sweep.

## Batch64 confirmation completed

Only batchsize changed32→64 in both matched arms; same architecture/loss,
8epochs, seeds42/43, cache and preprocessing. Results:

|Seed|Zero|Dense|Delta|Quality AP delta|
|---|---:|---:|---:|---:|
|42|13.584364|13.614087|+0.029723|+0.008258|
|43|13.404454|13.388647|-0.015808|+0.008680|

Mean score delta+0.006958. The initial batch32 gain did not
translate into a stable F1 advantage at the historical batch64 regime.
Quality AP improvements persist but do not establish an improvement of the
competition metric. **Do not promote this dense recipe to expanded extraction
or GPU fine-tuning now.** This is a bounded negative/mixed result for this
8x8patch decoder, not proof that every spatial representation is exhausted.
