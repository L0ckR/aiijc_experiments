# Requested full-data single and blend submissions

Status update: T4 became available after user reported capacity. Session
mesh-full-siglip created and device probe confirmed TeslaT4/15360MiB, CUDAtrue.
Second T4 rejected with TooManyAssignmentsError. SigLIP bundle upload is active
to /content/full_refit with automatic dispatch after checksum reconstruction.
DINO bundle staging started in parallel to /content/full_refit_dino on the same
session, --stage-only. DINO staging subsequently completed all40data chunks.
Remote probe showed14910MiB free; prior local last-four-block smoke allocations
were1.036GB(DINO) and2.792GB(SigLIP2). Started checksum-verified DINO dispatch
on this same T4; GPU compute will be shared, not two independent accelerators.
SigLIP upload encountered another timeout at chunk010 and was resumed in-place.
Earlier T4 ServiceUnavailable and L4 entitlement errors are historical. No new
full refit or submission should be claimed from local smoke outputs.

SigLIP upload process terminated on120second timeout for training.part.002;
this is a transfer failure, not evidence that the GPU runtime died. Added
--resume upload path with remote SHA256 checks, skipping matching files and
rejecting any directory already containing a dispatched job.pid. Resumed same
session/root, no runtime reset. DINO staging proceeds on the same session in
its separate directory. Full training not yet verified started at this update.

## Frozen recipe

- SigLIP2 SO400M384, 408 selected geometry features, last4 transformer blocks.
- DINOv2-B336, selected geometry, last4 transformer blocks, second blend source.
- Fresh head trained on all8964 rows for3epochs with cosine horizon40,
  AdamW5e-4/weight_decay.01. These are the best frozen-head epoch counts.
- Fine-tune SigLIP2 for1epoch and DINOv2 for3epochs, cosine horizon3,
  backbone lr1e-5/head5e-5, batch1/accumulation8, seed42. Epoch counts are from
  the best completed fine-tuned fold0 checkpoints, not chosen on test data.
- Geometry columns retained from validated recipe; median/mean/std refitted
  using all8964 training rows only. Test geometry never contributes to fit.
- Frozen descriptors are reused, not recomputed or averaged. Final model
  checkpoint contains complete trained image encoder and prediction head.
- PNG download uses exact organizer TAR ranges, 3,717,095,692bytes total and
  SHA256 verification for every file; no mesh downloads required remotely.

## Calibration evidence

outputs/full_refit/calibration.json freezes single and blended recipes using
the existing fold0 probabilities. Selected final blend is50%SigLIP2+50%DINOv2.
Nested within-fold weight/threshold calibration score14.321492;
same-fold tuned score14.601127. These are development estimates, not pristine
holdout/LB guarantees, because checkpoint/feature selection already used folds.
Single cross-calibrated score14.163815. None satisfies the >16 research goal.

## Launch after GPU allocation is available

From repository root, using .venv/bin/python:

```
colab new -s mesh-full-siglip --gpu T4
colab new -s mesh-full-dino --gpu T4
.venv/bin/python scripts/upload_full_refit_colab.py --variant siglip --session mesh-full-siglip
.venv/bin/python scripts/upload_full_refit_colab.py --variant dino --session mesh-full-dino
```

Uploads may be run in parallel on the two sessions. They dispatch detached
jobs; process handles/status/log are /content/full_refit/job.pid,
job_status.json, job.log. Inspect these before retrying; do not redispatch
after an observation timeout. Runtime pip-freeze is saved as environment.txt.

Download each result directory(checkpoint, probabilities, completion metadata)
to outputs/full_refit/{siglip,dino}/result, then run:

```
.venv/bin/python scripts/export_full_refit_pair.py
```

Final CSVs are output/spreadsheet/full_refit/submission_single.csv and
submission_blend.csv. Export refuses incomplete full refits and verifies669
unique matching IDs, required abstract column, exact platform column order,
and binary values. No test truth, leaderboard optimization or upload is used.

Local DINO refit smoke completed two frozen-head batches and two image steps,
including a verified actual backbone update. This only checks execution, not
the full training outcome or a new metric. Corrected RNG reset between stages
matches the original separate-process seeding. Rerun at
outputs/full_refit/dino/smoke_seeded completed successfully with actual backbone
updates. A live organizer HTTP range request returned206 and matched its PNG
SHA256. Latest T4 retry still returned Service Unavailable; no Colab jobs started.
