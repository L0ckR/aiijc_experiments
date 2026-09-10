# Independent completion audit

Prepared fail-closed GPU verifier. It requires a terminal four-fit result and separately pinned checkpoint hashes before execution. It replays all 4,988 calibration-plus-held rows from every loaded endpoint using the recorded B1 precision path, verifies exact saved raw/binary arrays, independently refits calibration and recomputes F1/AP, and reports 2,000-replicate paired conditional intervals for last4 minus the matched GPU head continuation.
