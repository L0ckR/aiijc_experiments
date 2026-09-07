# TRELLIS CPU32 voxel feasibility

**GO_CPU_VOXEL_PREPROCESSING_ONLY**. CPU32 triangle-surface voxel feasibility only; no GPU, checkpoint download, encoder forward, or training

Processed 32/32 meshes in 99.06s; peak RSS 293.8 MiB.

This is an isolated NumPy triangle–AABB SAT implementation of the pinned upstream surface-voxel contract. It preserves faces, does not close open meshes, and does not fill interiors. Open3D is absent, so this is not claimed bit-identical to its voxel grid.

Each output NPZ contains `occupancy` (`uint8`, 64×64×64) and is byte-stable; per-mesh timings, RSS, occupancies, triangle coverage, array hashes, and NPZ hashes are in `manifest.json`.

Fixture and determinism checks: `tests/test_single19_trellis_voxel.py`.
