# Quality data-priority audit

Completed descriptive CPU audit; no fitting, threshold search, oracle correction, or candidate score was performed. The actual stat10 fold0 reference replays at **14.389712623**, with quality F1 **0.728529121** and quality confusion TP/FP/FN **369/187/88**. The repository metric and the independent formula agree exactly.

The actionable error concentration is narrow. Of 187 quality false positives, 153 are single-defect objects. Sole `lowpoly` and sole `simple` contribute **45 + 44 = 89**, or **47.6% of all quality FP**; `noisy` contributes another 30. Quality false negatives are the 88 truly defect-free objects predicted bad. This supports a dedicated good-versus-lowpoly/simple visual residual test, evaluated against the fixed production quality output with outer fit/calibration/held separation. It does not support using true defect labels as an inference rule.

There is no measured fold-label or exact-duplicate explanation. Quality prevalence is 15.218%/15.447%/15.254% across folds 0/1/2, and every defect prevalence is similarly balanced. Hashing all **8,964 PNG and 8,964 NPZ files (17,928 files total)** found no byte-identical group in either representation, hence no exact cross-fold duplicate or exact-duplicate label conflict. This does not exclude transformed or near duplicates.

Raw source disagreement identifies hard rows but repeats an already rejected signal family: at threshold .5, 437/3003 rows have SigLIP/DINO/stat disagreement and production quality error is 34.32% there versus 4.87% on agreement rows. Mean source-probability standard deviation is .1810 on errors versus .0534 on correct rows. Previous probability-gated and neighbor-residual models did not turn this into stable gain, so disagreement should be used to define a review/training stratum, not proposed again as a standalone gate.

Raw quality ranking varies modestly by fold: SigLIP AP .7923/.8131/.7795, DINO .7654/.7982/.7758, stat .6218/.6723/.6552. Labels are balanced, but model/checkpoint provenance differs across the complete OOF sources; this is evidence to require foldwise reporting and source-version repair, not proof of domain shift.

Priorities:

1. Train one label-specific visual residual for `good` versus sole lowpoly/simple, with fixed production outputs outside quality and a preregistered nested evaluation. Report FP transitions for the 89 target errors and FN damage among the 88 good misses.
2. Use the repaired full-OOF protocol to require consistent per-fold effects before refit/export. The base OOF producers may have used outer-held labels for checkpoint development, so this remains meta-level development validation.
3. Treat the 437 disagreement rows as a curated annotation/representation audit set. Inspect label definitions and visual failure modes without changing labels; advance only a new input signal that improves held quality beyond the same raw probabilities.

Execution took **49.85 s wall time**, used **616,476 KiB peak RSS**, and exited successfully. Exact values and source hashes are in `results.json`; resource output is in `run.log`.
