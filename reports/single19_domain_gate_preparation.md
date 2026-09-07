# Domain learning-signal gate: prepared; CPU and authorized GPU smoke passed

One cached DINO-B backbone, patch14, full-frame224×224 normal maps. Exact
source snapshot4685c99dabffe5affac90bd99dbffd25801ae58d; source safetensors
already exists locally. Scripts force HF/Transformers offline mode before
imports and fail if exact cached source is absent. No download or Colab allocation was performed. After initial CPU preparation,
the parent explicitly authorized one local2step GPU smoke; it passed.
Full1000step training was subsequently authorized and started as a four-stage
sequential pipeline, session99786, initial training PID406697. See status below.

## Objective and isolation

512 objects selected by fixed multilabel-stratified seed20260906 from the
original fixed-screen **learning** split (fold2), each with6views. Subset
selection is label-aware; masked reconstruction objective does not use class
labels. No calibration/evaluation image enters adaptation. Exact IDs recorded
in reports/single19_domain_prepared/manifest.json.

Replace selected patch embeddings with a learned mask token BEFORE positional
embedding and any attention. Mask half the foreground patches and half the
background patches within each image; positions retained. Original pixels of
masked patches cannot enter any encoder token through this path. Encoder
patch_embed and first2 transformer blocks learn; remaining blocks stay frozen,
but gradient flows through them (no detach/no_grad); gradient checkpointing on.

Tiny decoder predicts14×14 normal vectors and foreground logits per patch.
Loss=angular error on masked foreground interiors (foreground mass>=.95) plus
0.1 foreground BCE over masked pixels. White/background angular loss is
zero; entirely blank images remain finite through mask BCE. This reconstructs
possibly defective observations; it does NOT supply clean targets or directly
learn quality. Falling reconstruction loss alone is not a successful gate.

Fixed budget≤1000 optimizer steps, defaultbatch2, seed42, LRbackbone1e-5,
LRdecoder1e-4, AdamW decay.01, cosine over exact budget. Save only the final
backbone. Smoke states are explicitly marked and cannot be extracted as
adapted candidates. No image augmentation/crop changes alongside objective.

## Fair downstream comparison

First two arms: source DINO-B224 without adaptation vs masked-adapted DINO-B224.
Both use new extraction at224, same exact source revision, FP32weights,
identical activation precision, cachefloat16, same full3074 fixed screen IDs.
Original336 descriptors cannot act as control. Descriptor remains CLS plus
mean patches,6views, geometry unchanged.

Each arm gets a **fresh** FrozenViewHead: fixed8epochs, seeds42/43, same
initialization/data order/optimizer/positive weights and train-only geometry
scaling. Downstream learning uses all historical learning rows;512 is solely
the adaptation subset. Thresholds/quality rule on calibration only; report
screen weighted F1, quality F1, quality AP. Stop if mean downstream gain is
nonpositive, even when angular loss decreases. Positive mixed-seed result
requires expanded confirmation, not promotion based on one maximum.

Optional third arm is implemented: supervised-only adaptation with the same
source,512objects/views/order/update budget/trainable early modules. It uses
11-label BCE on one view and discards that head before identical downstream
training. This is an attribution control (direct labels vs reconstruction),
not required before the first two-arm viability test. One-view labels are weak
supervision because not every defect appears in every view; report this caveat.

## Implementation and validation

- src/single19_domain.py: masking, patch layout, loss, trainable early layers.
- scripts/single19_domain_train.py: prepare-only / bounded training, CPU default.
- scripts/single19_domain_extract.py: matched unadapted/adapted224 caches.
- scripts/single19_domain_gate.py: strict metadata/split/precision checks and
  fixed CPU downstream gate (3threads).
- tests/test_single19_domain.py:6 tests passed. Includes raw-masked-pixel
  nonleakage, raster order, seeded masking, all-white differentiable finite
  loss, masked-only loss, real early update through frozen later blocks.

Real cached-weight CPU smoke2steps batch1 completed3.19s; patch projection
updatedmax1.5013e-5, last block bitwise unchanged. This proves execution and
backprop only. Logs single19_domain_cpu_smoke.log and follow-up
single19_domain_cpu_gradient_smoke.log additionally check first-block update.
No smoke backbone checkpoint retained.

## Resources and pipeline commands (current status below)

Actual authorized2step GPU smoke batch2 passed in2.29s: allocated peak
610,078,720B (0.568GiB), reserved689,963,008B (0.643GiB), hard allocator cap
3.5GiB. Patch update1.5013e-5, first-block update1.5497e-5, frozen last block
bitwise unchanged. Full1000steps conservatively~20min by cold smoke; warm
50step timing should refine this. No1000step score/runtime has been measured. Actual CPUbatch1 is~1.6s/step,
so a1000step CPU run is~27min before variability; defaultbatch2 may be slower.
This offers a local alternative if Colab allocation is scarce.512objects×6
view training can repeatedly revisit views; fixedsteps is the budget, not an
implicitly complete large pretraining schedule.

Each3074×6×1536FP16 downstream cache~54MiB, two arms~108MiB. Adapted backbone
checkpoint~330MiB. Paired extraction at224 should be much cheaper than
SigLIP384, but needs measured smoke; no hours-long launch before that check.

Pipeline commands (already authorized; see current completion status below):

```
.venv/bin/python scripts/single19_domain_train.py --device cuda --smoke-steps 2 --output reports/single19_domain_cuda_smoke
.venv/bin/python scripts/single19_domain_train.py --device cuda --steps 1000 --output models_research/single19_domain_masked
.venv/bin/python scripts/single19_domain_extract.py --device cuda --output data/single19_domain_original224
.venv/bin/python scripts/single19_domain_extract.py --device cuda --checkpoint models_research/single19_domain_masked/backbone.pt --output data/single19_domain_masked224
.venv/bin/python scripts/single19_domain_gate.py --original data/single19_domain_original224 --adapted data/single19_domain_masked224 --output reports/single19_domain_gate
```

At this stage implementation, CPU checks and authorized GPU smoke are complete; no downstream score,
LB prediction, or claim that this closes14→19 exists.

## Active full experiment (later authorization)

Pipeline session99786: masked1000steps → NEWoriginal224 extraction →
adapted224 extraction → paired CPUheads8epochs42/43. Dependency stages use
shell exit0 chaining; failed training cannot advance to downstream evaluation.
GPU allocator hard cap3.5GiB on training and BOTH extraction jobs.3CPUthreads.
Initial PID406697, shell406690; original2fine-tunes left untouched.
Outputs models_research/single19_domain_masked, data/single19_domain_original224,
data/single19_domain_masked224, reports/single19_domain_gate.
Logs reports/single19_domain_masked_train.log,
single19_domain_original224_extract.log, single19_domain_masked224_extract.log,
single19_domain_gate.log. No downstream score exists yet. Reconstruction loss
will not be presented as a quality/F1 improvement.

### Updated stage progress

Masked1000step training completed176.17s, peak610,078,720B. Patch projection
max update.00074247, first-block max update.00080307; frozen last block
unchanged. New original224 cache completed3074rows in657.32s. Adapted224
extraction is active (300rows/53s at snapshot); downstream heads remain pending.
These are process/gradient results, not F1 claims.
