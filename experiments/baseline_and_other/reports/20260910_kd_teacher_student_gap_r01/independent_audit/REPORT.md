# Independent audit of teacher–student gap analysis

Status: **PASS**.

I independently loaded the pinned Stack7 and KD prediction archives, verified the canonical 8,964-row order and outer-fold vector, and checked that the analyzed teacher raw tensor is exactly the saved full-11 `stack7_probability`. For all six outer/seed records and both pooled seed records, independently computed confusion counts, complementarity counts, quality cohorts, and per-target raw AP match the producer result exactly.

| statistic | Stack7 teacher | KD seed 42 | KD seed 43 |
|---|---:|---:|---:|
| quality TP | 1,038 | 1,065 | 1,024 |
| quality FP | 467 | 591 | 525 |
| quality FN | 334 | 307 | 348 |
| quality F1 | 0.721585 | 0.703435 | 0.701130 |
| quality raw AP | 0.796848 | 0.775729 | 0.777900 |
| mean raw AP across 11 outputs | 0.577529 | 0.569344 | 0.568624 |

For seed 42, quality cohorts are: both TP 968, teacher-only TP 70, student-only TP 97, both FN 237, teacher-only FP 93, student-only FP 217, and both FP 374. For seed 43 they are 951, 87, 73, 261, 121, 179, and 346 respectively. Across all 11 binary outputs, teacher-correct/student-wrong versus student-correct/teacher-wrong counts are 2,255 versus 1,635 for seed 42, and 1,893 versus 1,870 for seed 43.

These are descriptive differences between a seven-source meta ensemble and a single SigLIP-plus-geometry student, each using its own saved outer calibration. They do not estimate a causal distillation loss, an oracle gain, or an achievable output splice.

Producer results SHA-256: `03a9415d4734f2b23acf59a4d31f9fdfc6c1b3062dd1fd16001a40406dda36c3`.

Independent result SHA-256: `f01d5087147f74a3c7b3cda728ddbb0fe05d76c9f89cb23f0446fcf8ad528945`.
