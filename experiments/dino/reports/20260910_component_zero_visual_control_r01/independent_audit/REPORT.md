# Independent zero-visual control audit

**Status: PASS.** Both zero-token checkpoints match the original per-seed initial state and 40 epoch orders. Their 1,521 saved probabilities replay exactly, and calibration binaries, AP, F1, and score reproduce exactly.

Against zero extra visual tokens:

- Whole-object group tokens: +0.219669 for seed 42, CI [−0.242024, 0.702361]; +0.112158 for seed 43, CI [−0.490787, 0.706137].
- Own-sphere component tokens: +0.365958 for seed 42, CI [−0.137379, 0.887223]; +0.460717 for seed 43, CI [−0.133523, 1.092453].

The ordering is directionally consistent: component > whole > zero for both seeds. Every conditional interval crosses zero on the reused screen, so this remains development evidence rather than stable validation.
