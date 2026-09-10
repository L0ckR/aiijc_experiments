# Independent completion audit — semantic component r02

**PASS.** All six CPU checkpoints reproduce their saved 500-calibration + 1,021-screen raw tensors exactly (`max_abs = 0`) under the executed CPU4, deterministic, batch-64 context. Canonical 1,553/500/1,021 IDs, train-only geometry scaler, component artifact hashes, seeded initial states, 40 epoch orders, checkpoint/config lineage, v2 recipes, binaries, AP, per-label F1, TP/FP/FN and aggregate scores all replay.

An independent NumPy confusion implementation reproduces every per-label F1 exactly. Its aggregate differs from sklearn by at most 1.78e-15 solely from summation order.

| Contrast | Seed | Delta | Conditional paired 95% CI |
|---|---:|---:|---:|
| part − whole | 42 | -0.380974 | [-0.807665, 0.052678] |
| part − whole | 43 | -0.261967 | [-0.637531, 0.103667] |
| part − zero | 42 | +0.056891 | [-0.413872, 0.546802] |
| part − zero | 43 | +0.036455 | [-0.455002, 0.549674] |
| whole − zero | 42 | +0.437865 | [0.002835, 0.896419] |
| whole − zero | 43 | +0.298423 | [-0.208860, 0.814819] |

The intended incremental treatment, own-part tokens versus matched whole-object tokens, is negative for both seeds. The small part-versus-zero deltas are uncertain. These are conditional intervals on reused screen development rows and fixed predictions; they are not pristine validation or promotion evidence.
