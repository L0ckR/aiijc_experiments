# Independent geometry data audit

**PASS.** Canonical r03 preserves each ordered triangle, winding and multiplicity under genuine vertex and face-row permutations and produces bit-exact 16/16 feature vectors. The addendum uses the actual full-refit `stat_current` models and cleaned808 input, replaces exactly 487 stat-family columns, keeps 321 other columns fixed, and replays its original-order control at zero probability delta.

The addendum is an in-sample sensitivity diagnostic on 16 training rows. It has no calibrated binaries or score, and it does not show the permutation effect across all data. Canonicalization is validated only for row permutations, not rotation or remeshing.
