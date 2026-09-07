# FP32 integration status

The final reproduction entry point now disables TF32, reads the verified
`outputs/fp32_replay/ensemble.json` recipe and compares against its sibling
`submission.csv`. Cached export passed with SHA256
`c2927f42c3c22cd5ccbb8505be84cd2396cc31ea3461b08afde8a285ffd9b122`.
All 23 unit tests passed. Historical references and raw model caches are preserved.

The visualization notebook uses the same recipe, writes a separate CSV, asserts
byte equality against the reference, and disables TF32 for component explanations.
Full CPU execution completed successfully (nbconvert exit 0); output is
`notebooks/visualization_fp32_executed.ipynb` (4,185,182 bytes). CSV schema,
669 test IDs, binary values, probability thresholds and manifest hashes passed.
The notebook retains the distinction between component explanations, confirmed
OOF mistakes and test examples without hidden ground truth.

The presentation builder now reads the new executed notebook. Full updated
`scripts/reproduce_final.py` checkpoint inference is still running in session
20854, parent PID 226328, log `reports/final_fp32_reproduction.log`.
Do not start another full replay while it is active or overwrite its isolated
`outputs/final_replay` directory. The earlier complete isolated FP32 replay
already matched the actual Colab T4 CSV exactly.

Pending: finish the entry-point check; rebuild and verify the final bundle;
execute the complete updated bootstrap notebook in clean Colab. Leaderboard
score and top-1 rank remain unverified and require platform access/results.

## Updated entry-point verification completed

Session 20854 finished with exit 0. The updated `reproduce_final.py` ran all
three image families from checkpoints, blended isolated raw probabilities,
validated all 669 rows, and reproduced the same reference SHA256 exactly.
Evidence: `reports/final_fp32_reproduction.log` and
`outputs/submission_reproduced.csv`. No local replay remains active.

The bundle was rebuilt with 151 files (2,088,028,160 bytes); all archived
SHA256 hashes and four FP32 raw-probability dependencies were checked.
Archive SHA256: `692432504cc371d8c3998ddad5bf210adb8b5c8d5a7ff089ac50ac263b2ce98b`.
It is being transferred to fresh T4 session `ai-challenge-fp32-final` in tool
session 37675. Transfer directory: `/tmp/aic-fp32-transfer-7GIC7V`;
parts 000–062. The archive predates this status paragraph; do not rebuild it
during transfer. Remote launch helper in that temporary directory verifies
the archive hash before executing the unchanged bootstrap notebook.
