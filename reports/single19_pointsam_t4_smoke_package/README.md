# Prepared Point-SAM T4 smoke

**Prepared only, strictly after PointNeXt-v2.** No GPU, Colab, watcher, remote request, or current-job action has occurred.

An approved fresh T4 execution must use `timeout 300s`, require at least 11 GiB free, download only the author-pinned 1,244,245,632-byte checkpoint and verify its SHA-256, then strict-load the `pc_encoder` keys. It must verify pinned torkit3d FPS semantics, pinned Apex FusedLayerNorm behavior, and grouping/KNN equivalence before a single raw 10,000 XYZ+neutral-RGB sample. The forward must use source-config **1024 groups × 256 neighbors**, not the README 512×64 override; ambiguity or any semantic mismatch fails closed. Record output shape, finite values, exact repeat, and peak memory. No prompt/mask decoder or training is permitted.
