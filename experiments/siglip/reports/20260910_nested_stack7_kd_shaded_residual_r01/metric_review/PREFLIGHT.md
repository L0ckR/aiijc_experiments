# Independent pre-execution metric review

Status: **PASS for registration/execution at the reviewed bytes**. This is a static CPU review; no fit or held-out outcome was computed.

Reviewed runner SHA-256: `8ecb4594b4eb3e0f4cf7fbe347cd2e45f1b11def132e2c794c1b17c6a30aeb5b`.
Reviewed config SHA-256: `f7f8f987920e0939184d3ef7be6a4fec8a2f60ad092437f39b5a8e04bbb90275`.

The runner now fails closed over the 12 original Stack7-KD records and checkpoints. It checks the exact outer/seed/arm set, dev/calibration/held IDs, initial and order hashes, update counts, checkpoint fields, teacher/config lineage, and reconstructs all 40 seeded epoch permutations. The configured geometry reference is correctly the original hard-arm checkpoint, whose saved train-only scaler is compared numerically with the newly reconstructed scaler.

Both arms use the original temperature-2 KD loss, AdamW settings, cosine schedule, gradient clipping and original orders. The wrapper constructs the original base first and initializes its new branch inside a CPU RNG fork. The zero arm exits before branch computation; unused branch parameters have no gradients. The targeted one-step test confirms the zero wrapper produces the same base update as the original model. The shaded arm alone adds the zero-initialized residual from per-view L2-normalized shaded-CLIP descriptors.

Evaluation staging is sound: all 12 models are fit and reloaded, exact zero-arm raw replay is checked, and the raw archive is saved before calibration labels are read. All recipes and binaries are then frozen, including exact zero-arm binary replay, before held labels are read. Final staged files and checkpoints are hash-checked before results are written. Pooled inference uses canonical 8,964 IDs and the bootstrap resamples within outer fold.

Targeted validation: `PYTHONPATH=. .venv/bin/python tests/test_shaded_siglip_kd_residual_head.py -v` passed 3/3 tests. These cover RNG preservation and exact zero logits, exact one-step base optimizer behavior with branch gradients absent, and gradient reachability of the enabled residual branch.

Limits: this review verifies the planned mechanism and gates, not a beneficial effect. The outer folds are reused development data. Runtime artifacts and numerical claims require a separate completion audit after execution.
