# Cross-process numerical audit

Completed four sequential fresh processes on the same 16 training objects. Coordinate, grid-coordinate and 11-channel feature byte hashes match exactly across all processes. Thus preprocessing mismatch does not explain the failed extraction replay.

Maximum pairwise absolute differences were 0.0011620522 for the 512-dimensional embedding and 0.0005178452 for the six scores. Both single-forward and repeated-forward processes differ; this is not specific to the one-versus-two-call pattern. Torch matmul TF32 and spconv TF32 were disabled; cuDNN TF32 was enabled. The current evidence identifies numerical backend instability but does not yet prove which operator causes it.

The original 1e-5 gate remains failed; original sources, results and thresholds remain unchanged. A separately preregistered Native sparse-convolution variant will force Native algorithms and FP32 accumulation and disable all three TF32 flags while retaining original FlashAttention and strict pretrained weights. Two fresh processes must pass the same 1e-5 gate before streaming extraction is attempted. No challenge scores or labels were used.
