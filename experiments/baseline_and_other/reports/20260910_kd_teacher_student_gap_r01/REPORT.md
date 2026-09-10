# Frozen Stack7 teacher versus SigLIP-KD student

Read-only comparison of the same 8,964 pooled outer-held objects. Both models retain their separate, previously frozen calibration recipes. No fitting, threshold adjustment, output replacement or oracle selection.

| Seed | Teacher score | Student score | Teacher − student: quality points | Defect points | Total points |
|---:|---:|---:|---:|---:|---:|
| 42 | 14.252818 | 13.921632 | +0.181504 | +0.149683 | +0.331186 |
| 43 | 14.252818 | 13.865476 | +0.204552 | +0.182790 | +0.387342 |

Quality is the largest individual contribution to the remaining teacher/student gap. Teacher TP/FP/FN are 1,038/467/334. Student seed42 has 1,065/591/307; seed43 has 1,024/525/348. Thus the teacher advantage includes fewer false-good predictions, not simply more good recall.

| Seed | Good found only by teacher | Good found only by student | Good missed by both | Bad falsely good only by teacher | Bad falsely good only by student |
|---:|---:|---:|---:|---:|---:|
| 42 | 70 | 97 | 237 | 93 | 217 |
| 43 | 87 | 73 | 261 | 121 | 179 |

The largest consistent defect F1 gap in score points is lowpoly (+0.045092/+0.045878), followed by abstract (+0.031566/+0.038254). Raw quality AP favors the teacher by about +0.02112/+0.01895. Raw lowpoly AP also favors it by about +0.02832/+0.03036. Some other labels already favor the student; the teacher is not a per-object upper bound.

## Interpretation and limits

This comparison describes where the models differ. It does not establish insufficient head capacity, missing modality, an achievable recovery of teacher-only hits, or a route to19. The teacher uses seven producers and a meta-model; the student uses one SigLIP encoder plus geometry. Their architectures, information sources and calibration differ. The held partitions have a history of research use.

The current GPU continuation is the matched single-encoder adaptation check. A separate proposed CPU residual comparison will test existing shaded CLIP on top of the exact strong KD control. That candidate would be one joint classifier with two frozen encoders, not output blending or single-encoder distillation.

## Reproduction

Command: `PYTHONPATH=. .venv/bin/python scripts/analyze_kd_teacher_student_gap_r01.py --config experiments/baseline_and_other/reports/20260910_kd_teacher_student_gap_r01/config.json`. Primary source: [output/results.json](output/results.json), `pooled` and `outer_records`. Runtime 0.419s. Canonical labels, prediction order and input digests checked before analysis. Two targeted tests pass via `unittest discover`; an earlier direct module invocation failed because tests is not a Python package and did not execute the analysis.

Independent numerical verification **PASS**: [saved verifier](independent_audit/audit.py), [verification_r02.json](independent_audit/verification_r02.json). The initial ad hoc checker had no retained source; its earlier result is preserved separately. The fresh saved verifier checks all six outer/seed and both pooled summaries exactly. Root read the actual saved implementation before accepting this result.
