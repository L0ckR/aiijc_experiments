# Independent CPU review: dense SigLIP gate

Reviewed `src/single19_dense.py`, `scripts/single19_dense_extract.py`, `scripts/single19_dense_train.py`, and corresponding tests. No GPU used by reviewer; no other agent's files edited.

## Preserved information

Existing SigLIP384 cache is `(8964,6,2304)`, concatenating pretrained attention pooling and patch-token mean. SigLIP has no CLS prefix. Dense extractor copies these global features exactly, and independently saves foreground-weighted8x8 spatial bins per full view. Raw foreground is RGB minimum<245 before normalization; full-frame coordinates and occupancy preserve size information.

CPU inspection of the two-object smoke confirmed:

- Global feature arrays exactly equal source cache rows after ID alignment (`np.array_equal`).
- Spatial shape `(2,6,64,1152)`; tokens and occupancy finite.
- Occupancy in[0,1]; zero-occupancy cells contain exactly zero tokens.
- New half-encoder recomputed global probe differs from old globals by at most0.015625, cosine similarity at least0.999976. This does not alter shared global inputs because the exact old values are copied.

## Control and protocol

Zero-spatial control zeros tokens and occupancy. Although coordinate embeddings remain constructed internally, all nonnull tokens are masked from attention. The remaining learned null token is sample-independent. This removes image-specific spatial signals without changing parameter shapes or the global branch. Empty objects have defined softmax and finite outputs.

Training script checks exact manifest coverage/disjoint IDs, requires train original fold2 and calibration/screen original fold1, fits geometry preprocessing only on train, uses fixed epochs and calibrates thresholds/quality rule only on calibration. Candidate/control use same initialization seed, batch order and architecture. Probability concatenation correctly matches calibration then screen labels. Historical screen reuse remains selection bias; this is not an untouched holdout.

All5 new unittest cases passed on CPU: spatial raster/masks, global descriptor prefix/no-prefix, zero-control invariance, finite gradients and exact ID alignment. Direct invocation with the real incomplete two-object smoke cache raised `ValueError: Smoke cache cannot be used for screen` before output/training.

No blocking numerical/protocol issue found in reviewed normal path. Suggested small hardening to implementation agent: validate positive pooling grid explicitly; validate dense dimensions against known `(len(ids),6,64,1152)` and meta.rows against len(ids), not only meta.shape; preserve immutable manifest ID hash for provenance. These suggestions do not constitute an achieved model score. Full cache extraction and trained dense/control comparisons remain pending.
