# TRELLIS SparseStructureEncoder CPU smoke

**NO_GO_CPU_FORWARD_WITHIN_600_SECONDS**. The exact 119,068,016-byte checkpoint passed SHA-256, all 74 keys, all tensor shapes, and `strict=True` loading. A CPU no-grad posterior-mean forward on one real 64³ occupancy was terminated at the 600-second cap before its first result.

Therefore no output shape, finiteness, or repeatability is claimed. GPU, decoder, cache expansion, and training were not run.
