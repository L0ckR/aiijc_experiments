# Coordinate-order resource gate

The corrected r03 wrapper lexicographically orders vertex coordinates, remaps indices, and sorts faces by their **nine ordered corner coordinates**. It retains duplicate vertex rows, duplicate faces, winding, and corner order; it does not weld or remove geometry.

On the same 16 fixed large training meshes, original and vertex/face-row-permuted meshes produce exactly equal ordered vertex and triangle coordinate arrays and **exactly equal 487 v2 features for all 16 objects**. The maximum feature difference is **0.0**, versus **4096.714074** for the retained raw v2 controls. Computation took 41.03 seconds. This establishes invariance only for the tested row permutations; it is not invariance to rotation, remeshing, or corner reorder, and it is not a classifier score improvement.

Primary evidence: [config_r03.json](config_r03.json), [results](r03/results.json), [vectors](r03/vectors.npz), and three synthetic regression tests in `tests/test_canonical_stat_order.py`. The raw control vectors are reused under their fixed SHA; canonical features are freshly recomputed from both mesh versions.

Earlier implementations are preserved as implementation failures. r01 sorted by remapped vertex indices, which do not identify duplicate-coordinate ties consistently; its maximum difference18599.11 is not a valid negative result for coordinate canonicalization. r02 sorted coordinate components independently and failed its geometry equality assertion. r03 uses all nine ordered coordinates, fixing both errors. No production cache, trained production model, fold, or submission was replaced.
