# Train-only duplicate/label-consistency audit

**Decision: do not clean labels or launch a duplicate-aware training gate.** No evidence of contradictory identical or sufficiently near-identical complete inputs was found.

The earlier independent full audit already established8964 unique PNG byte hashes, decoded RGB hashes and exact frozen SigLIP arrays (`reports/single19_cpu_duplicate_audit`). Its saved hashes were reused; this task did not repeat the expensive image decoding. Thus exact complete-image-plus-geometry collisions cannot explain the plateau. Their mathematical upper bound is20, which is vacuous and does not prove attainability.

New work examined only the exact1553 original-fold2 training IDs from the compact manifest. Calibration, screen, fold0 and test objects were excluded from near-neighbor analysis. Every pair was compared using the average cosine of corresponding six canonical SigLIP views; selected geometry statistics were standardized using these training rows only. Four thresholds were specified before inspecting label disagreement:

| Group rule | Average view cosine | Minimum cosine of each view | Geometry standardized RMS | Edges / groups |
|---|---:|---:|---:|---:|
| Loose visual |≥.98|≥.95|unconstrained|0 /0|
| Strict visual |≥.995|≥.99|unconstrained|0 /0|
| Strict visual+geometry |≥.995|≥.99|≤.10|0 /0|
| Near-exact visual+geometry |≥.999|≥.995|≤.05|0 /0|

Nearest-neighbor average cosine: median .85266,95th percentile .90777,maximum .94703. Consequently, every group is a singleton and all four forced-group prediction ceilings equal20. Thresholds were not relaxed after seeing labels to manufacture a noise finding.

The20 closest distinct pairs were retained only as descriptive examples:8 differ in at least one defect label;1 differs in quality. The strongest pair differs in set/quality, but cosine .94703 (worst corresponding view .91965) and standardized geometry RMS .68369 are far from identical inputs. A model can legitimately distinguish these objects. No contradiction or mandatory shared prediction can be inferred.

All1553 checked labels are binary;234 are quality-positive. Quality-positive with any defect:0; quality-negative without defects:0. These counts give no evidence of internal inconsistency in the checked subset. The implementation normally learns quality separately, so the diagnostic does not impose an additional annotation rule or overwrite any labels.

Limits: very similar semantic meshes may still have different defects; embeddings can miss subtle differences. Conversely, this finite subset and these thresholds do not exclude semantic annotation noise across the full data. The saved full-input exact audit and new conservative near-neighbor audit provide no basis for automatic relabelling, neighbor-majority smoothing or a group-aware standalone gate. Current kNN failures also caution against equating semantic proximity with shared defect targets.

Runtime1.81s,CPU2 threads, no GPU/training/network. Two tests passed: connected-component handling and exact forced-groupF1 ceiling against brute force. Details, source hashes, thresholds and20 example pairs: `audit.json`. `single19_near_duplicate_audit_threshold_only` preserves the earlier threshold-only output; the current report adds descriptive nearest pairs without changing thresholds or conclusions.
