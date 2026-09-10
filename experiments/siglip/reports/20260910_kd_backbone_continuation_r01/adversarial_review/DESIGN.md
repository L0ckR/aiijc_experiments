# Matched SigLIP KD continuation: design and compute review

2026-09-10. Read-only review of `metric_review/INPUT_CONTRACT.md`, the actual resource-probe source/config/results and the live model/head implementation. No ML execution, tests, metrics or shared/source edits. The full continuation producer/config was not present when this review began; this is a design review, not a certification of its future implementation.

**Decision: the fixed outer0, two-seed, three-epoch head-only versus last-four-block continuation is a sensible bounded next contrast. Prefer a cached-descriptor head-only control with the same GPU head execution, subject to the proposed train-only cached-versus-live update comparison. Do not repeat live frozen-encoder forwards for every control epoch merely to make the two arms look syntactically similar. Account for final inference/replay when allocating the GPU window.**

## Actual probe evidence

`experiments/siglip/reports/20260910_kd_backbone_probe_r01/output/results.json` is completed, SHA `9c009a3e70fab8fa324c87473bd4e7b8c0badd2d037fbfcf57ae156ed3fd7dc7`. It is a train-only 32-object probe with four discarded optimizer updates per arm, not a score or a reusable trained model.

| Measured property | Frozen backbone | Last four blocks + norm |
|---|---:|---:|
| Training time, 32 objects / 4 updates | 2.503449 s | 2.935314 s |
| Peak allocated memory | 1.907 GB | 2.872 GB |
| Live versus historical descriptor max error | 0 | 0 |
| Initial raw output versus frozen-arm GPU output | 0 | 0 |

The last-four arm has 60,960,320 trainable backbone parameters; the recorded exact name-set check includes blocks23–26 and final norm, with the attention pool frozen. Each selected block receives finite positive gradients. There were no skipped updates.

The recorded old cached CPU-head versus live GPU-head probability difference is `8.106231689453125e-5`, **despite exact descriptor equality**. These calls also differ in batch shape (32 versus1). Therefore this observation does not establish descriptor drift; it reflects a head execution/batching difference in the tested paths. Do not credit that difference to feature adaptation or use it to discard the original student. Descriptor equality on 32 train objects is strong implementation evidence, not a proof of equality on every row or every later trainable forward.

## Scientific contrast and controls

Preserve each seed's existing KD40 head, outer0 dev3976/cal1985/held3003 IDs, dev-fitted geometry and temperature-2 teacher tensor. Both arms receive the same new sample orders, three-epoch horizon, microbatch1/accumulation8, head optimizer schedule, KD objective and calibration procedure. There are **1491 optimizer updates per continuation**: `(3976/8) * 3`. This dev partition divides exactly into groups of eight; keep the actual sample-count accumulation implementation consistent between arms.

Use the same current GPU head/runtime at the start of both arms. The historical CPU frozen endpoint is an additional reference. Its difference from either continuation combines extra training, optimizer reset and runtime/batching changes. Only the matched head-only-versus-adapted contrast addresses the benefit of allowing the backbone suffix to learn under this new recipe. Global gradient clipping also couples the newly enabled backbone gradients to head updates; describe the treatment as end-to-end suffix adaptation, not a pure descriptor substitution with an unchanged head trajectory.

Outer0 is an already specified development partition, not a fold chosen after comparing its new outcomes. Keep both seeds and both arms. A positive result would support this fixed adaptation recipe on reused development, not cross-fold stability, >19 or leaderboard promotion. No teacher refit or old-head retraining is needed to make the comparison meaningful.

## Cached head-only control is valid with a narrower parity question

The backbone is frozen and kept in eval mode, input transforms are fixed and the descriptor interface includes the same float16-to-float32 round trip. A once-computed descriptor cache can therefore replace repeated encoder evaluation in the head-only arm. It may cover evaluation rows without label leakage because the encoder and transform are fixed independently of those targets.

Use current live descriptors or an explicitly verified equivalent source, identical row/view ordering, and the **same GPU FP32 head, B1 accumulation and dropout/update schedule**. Reseed after model construction/cache preparation so the control's dropout does not inherit different initialization RNG consumption. The proposed small train-only comparison should check the actual head inputs, forward/loss, gradients and resulting head update for cached versus live-frozen execution. It tests the implementation substitution; it should not become a demand for exact historical full-training scalar norms. Do not silently replace the cached control with CPU/B64 training, normalize descriptors, omit the float16 round trip, or change the tail accumulation.

The probe's current data provide no evidence that a 32GB prefix cache is necessary. Such a cache can be valid if captured at the exact input to block23 from an eval/frozen prefix, without extra lossy casts or changed preprocessing. But it creates a new interface and substantial storage/I/O. Do not postpone the main comparison for speculative prefix-cache engineering; adopt it only if an actual bounded timing/parity check shows meaningful end-to-end savings. No additional teacher or model search is recommended here.

## Budget objection: training-only estimates substantially understate the job

Linear extrapolation from the observed 32-object probe gives roughly **15.6 minutes per fully live frozen-head fit** and **18.2 minutes per last-four fit**. Four fully live fits would therefore take about **67.6 minutes of training alone**, not a short CPU-style continuation.

Each final model also predicts **4988 calibration+held objects**, and saved-checkpoint replay repeats that forward. The observed last-four initialization inference took about2.90 seconds per32 objects. At that rate, one pass over4988 objects is approximately7.5 minutes; four model/replay pairs could add about60 minutes. These extrapolations include small-probe overhead and are not guaranteed runtimes, but the omitted term is large.

Caching the frozen control avoids roughly31 minutes of repeated encoder training forwards across its two seeds and makes its final head inference cheap. A fresh full8964 descriptor extraction could itself cost around14 minutes at the measured rate; the two adapted fits and their raw/replay passes remain roughly67 minutes together. Thus an optimized run is still plausibly an **80-minute-scale** GPU allocation before smaller overheads, rather than a few-minute experiment. If the existing exact-interface cache can be reused with a defensible documented parity check, the extraction cost may be avoided. Report estimates as estimates and update from actual first-arm progress.

This expense is defensible after the six-pair KD improvement and the profile-control result; it is more directly connected to the observed signal than rebuilding the teacher. It remains a fixed four-endpoint experiment, not an automatic epoch/depth grid. Save all four raw endpoints before calibration and all recipes/binaries before held evaluation. Use actual replay errors in reporting and avoid redundant full-GPU replay rounds that answer no new question.
