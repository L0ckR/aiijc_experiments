# Independent adapted-descriptor extraction preflight

Status: **READY AFTER CONTINUATION AUDIT BINDING**. No extraction, GPU inference, or model fitting was run.

The extractor preserves the established descriptor interface: six 384-pixel views in `MultiViewDatasetStrict` order, the original SigLIP transform, batch size one, fp16 autocast, `forward_head(..., pre_logits=True)` pooled 1,152-vector concatenated with the mean of the 1,152-dimensional patch tokens, then explicit fp16 cache quantization. Downstream refitting must cast this cache to float32 without L2 normalization.

The extractor now gates the continuation result, its exact last4 seed checkpoint, the outer-0 dev/calibration/held partitions, checkpoint parent config, and the independently audited four-endpoint result. The audit binding must name all four continuation checkpoint hashes and report both full raw and binary replay flags as true. The 8,964 source PNG hashes are compared with the preregistered continuation manifest before inference and recomputed after inference.

Every emitted descriptor row is checked for `[6,2304]` shape and finite values. Completion requires exactly 8,964 writes, a reopened finite fp16 `[8964,6,2304]` array, canonical IDs, unchanged config and inputs, repeated continuation lineage checks, and unchanged PNG bytes.

The two seed configs deliberately leave `independent_audit_results_sha256` unset and omit that nonexistent result from `input_sha256`. Root must bind the terminal PASS result and add its exact pin before registration. The adapted representation plus a fresh matched 40-epoch head refit is a joint representation/refit comparison; it does not isolate a pure backbone-training effect.
