# Independent remaining-scope review

Read-only review of archived user audit, AUDIT_CLOSURE.md, current sources and completed artifacts. No training, recalibration or remote execution performed here.

## Mandatory delivery closure

The remaining delivery gate is an actual Colab raw669→selected stat10 submission execution with `exact_binary_reproduction=true` and zero changed cells. Merely completing the launcher, installing dependencies, or producing results.json does not satisfy that gate. `reproduce_stat10_from_raw.py` currently returns normally even when final changed_cells is nonzero, and the launcher reports execution completed with the boolean. Therefore acceptance must explicitly inspect this boolean; process exit0 alone is insufficient. This is transparent in the artifact, not evidence of a successful reproduction.

The current CLI exit1/non-JSON output has no established cause from the source review. Top-level imports occur before the first stage JSON, so import/dependency failures can produce only stderr traceback. Read actual stderr before assigning a cause.

## Completed corrections versus stale closure text

- ConvNeXt reflection: all18 cells completed using original r01's four saved fits plus r02's two recovery fits. Binary calibration replay, initialization hashes, epoch orders and all6 checkpoint training-ID lists pass. Foreground-trained own TTA improves over legacy TTA in both seeds; legacy-trained models lose when switched to foreground TTA. Keep existing checkpoint/calibration contracts.
- Spatial adaptation: full frozen/last4 joint spatial-global SigLIP test completed and audited. Score deltas +.277211/−.067811; raw quality AP slightly negative both seeds. This closes the requested bounded experiment, not a positive-performance claim.
- Geometry all-r02 and geometry OOF producer cards are completed. Geometry-to-production comparison is an empirical extension, not a remaining fix to the sampler/topology implementation. Historical proxies remain unchanged deliberately for saved-weight replay.
- Global-area sampling matched ablation is already measured. Repeating it at larger scale is optional confirmation; the correction is no longer an absent implementation.
- Threshold boundaries, alias ingestion, README CLI, fail-closed ensemble inputs and explicit reflection modes have tests and versioned remedies. Old executed recipes intentionally stay legacy.
- Seven-source complementarity now has separate-block semantics and explicit development caveats. Strict nesting was demonstrated for three newly trained frozen-feature sources, not for the historical seven producers. A claim of fully nested historical-seven reconstruction would still require new work; the current narrower claim is correct.

AUDIT_CLOSURE.md still describes reflection/geometry as active and spatial as prepared. Update these statuses using the completed artifacts rather than treating them as unresolved jobs. Original SOURCE_REVIEW.md remains a historical snapshot and should not be rewritten.

## Raw replay source/runtime review

The raw replay matches the full-refit image source for model class, strict checkpoint load, batch1, six-view bicubic preprocessing, configured normalization, eval mode and default CUDA FP16 autocast. Both original trainer and replay enable TF32 and disable cuDNN benchmarking. Authoritative test order and reference submission order are both already sorted. No new labels or reference predictions enter inference; references are used only for parity checks. Quality is reconstructed from .5Sig+.5DINO; stat enters only defect thresholds.

Largest unresolved numerical risk: local Torch2.14/4070 versus remote Torch2.11/T4. T4 lacks the local TF32 execution path; FP16 attention and FP32-head kernel differences can move a near-threshold example. Same version strings for other packages do not prove numerical parity. Existing component raw-probability deltas and final binary comparison will quantify it. Do not weaken the output gate retrospectively or silently retune thresholds.

The environment preparer pins package versions and the launcher checks them after preparation, but exact CUDA initialization and full execution remain required. No specific missing import or incompatible wheel was established by this read-only review. Current requirements plus timm dependencies cover directly imported model/feature libraries; actual installation logs are authoritative.

## Subsequent concrete recovery finding

The retrieved remote traceback subsequently established `KeyError: cfg['mean']` for DINO. The original full-refit producer uses configured normalization with ImageNet fallback; r01 replay incorrectly required explicit keys. New immutable recovery runners r02/r03 restore this exact resolver and pass actual local DINO/SigLIP config tests. The first Colab VM later disappeared. Prepared r03 therefore records an explicit two-runtime provenance chain: already completed raw mesh extraction and hash-pinned feature CSVs from r01, followed by only verified PNG download and model inference on replacement Colab. This is not a claim of fresh mesh extraction in the replacement runtime. Final exact-binary acceptance remains outstanding until r03 actually completes.

## Subsequent local execution result

`20260908_stat10_local_raw_recovery_r01` completed corrected r02 locally on all669 objects in72.829s. All three newly generated component CSVs and final selected submission are byte-identical to references; independent frozen-recipe replay passed. The original reported raw-array versus CSV differences around3e-8 are decimal serialization comparisons, not differences between regenerated CSVs. This closes the concrete normalization/runtime path locally. Remote Colab acceptance remains open because the original VM disappeared and replacement allocation was unavailable.
