# Independent completion audit v3

**PASS.** The verifier recreates the execution context (`torch.set_num_threads(4)`, float32 tensors, batch 64) and obtains bit-exact raw probabilities for every calibration and held tensor across all six fits (`max_abs = 0`).

It independently validates all pinned inputs; canonical binary labels before casting; disjoint dev/cal/held IDs and exactly-once held coverage of all 8,964 rows; dev-only geometry median/mean/std and positive weight; seeded initialization and all eight saved epoch orders; checkpoint/config/source lineage; saved raw row IDs; v2 threshold recipes; saved per-fold and pooled binaries; AP, F1, confusion counts, and competition scores. All ten defect columns are unchanged.

Seed 42 scores 13.913035174143147 (delta -0.3397829265505372; conditional 95% CI [-0.49395229262255236, -0.17981374014883347]). Seed 43 scores 13.885164308842487 (delta -0.36765379185119684; CI [-0.5317388688918258, -0.20631465655136674]). Baseline replay is exactly 14.252818100693684.

The result is negative for both seeds. It is apples-aligned to the outer partitions for this fixed quality head, while remaining reused development evidence rather than pristine validation.

Earlier verifier evidence remains preserved: v1 failed from an auditor-created float64 tensor; v2 reproduced metrics but used a different thread context and an unjustified raw tolerance. Neither indicates a producer defect. v3 resolves both issues without modifying training artifacts.
