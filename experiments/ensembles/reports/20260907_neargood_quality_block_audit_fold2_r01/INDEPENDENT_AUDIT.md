# Independent audit

PASS. All four binary matrices were reconstructed from the saved raw tensors, saved split-specific recipes, and `src/block_calibration.py`; every cell matches. All four scores replay exactly. Each of the three calibration/held partitions is disjoint and covers every one of the 2,996 fold2 rows exactly once. Recorded source hashes are unchanged.

The raw block contract is exact: quality-source tensors are `.5 SigLIP + .5 DINO` over all 11 channels; defect tensors are `.45 SigLIP + .45 DINO + .10 stat` over the ten defect channels. The direct quality cell is `.5/.5` in both protocols. Separate calibration changes only quality binaries; defect binaries are identical to the coupled protocol. The four helper unit tests pass, including both directional source-isolation checks.

Independent metric and bootstrap replay:

- Historical coupled: near-good − old = **+.176903897**, decomposed as quality **+.127626295** and defects **+.049277601**; conditional 500-bootstrap CI `[-.005776, .395448]`.
- Production-separate: near-good − old = **+.248680403**, decomposed as quality **+.199402801** and defects **+.049277601**; conditional 500-bootstrap CI `[.055642, .439864]`.
- The saved deltas, decompositions, and both bootstrap intervals match independently with zero numerical discrepancy.

This is strong development evidence for retaining the near-good branch and the separate production calibration recipe. It is not an independent model-training comparison: old SigLIP is selected epoch2, near-good is epoch1, and fold2 labels have been reused in project development. The score **14.587556222** is a local fold2 score, not a leaderboard result or expected LB. A test export must use separately transferred quality and defect recipes and requires its own source/checkpoint lineage audit.
