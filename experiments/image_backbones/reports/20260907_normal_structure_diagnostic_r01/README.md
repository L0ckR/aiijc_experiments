# Normal structure diagnostic r01

This CPU-only descriptive run asks whether spatial and directional normal-map morphology contains information absent from current mean roughness summaries. It does not train a classifier or estimate F1.

The existing image statistic computes interior RGB-difference magnitude horizontally at offsets 1/2/4 and reports mean/q90; existing mesh statistics also report local PCA roughness at k=8/24/64. The new fixed block decodes normalized RGB normals and measures `1-cosine` horizontally, vertically, and along both diagonals at scales 1/2/4. It also records directional anisotropy, diagonal/axial balance, lag-1 residual coherence, high-residual density, and largest connected high-residual component. Every endpoint lies inside an eroded foreground mask.

The sample has 25 rows each from quality, lowpoly, noisy, and other strata. The four targeted cases are included once, and the remaining 96 rows are selected deterministically with seed 20260907. Labels define reporting strata only. All 66 fixed new features are present in `results.json` and `features.csv`; no result-dependent feature selection was performed.

## Findings

- Existing mean gradient/roughness controls have maximum absolute SMD `0.339` for quality versus lowpoly and `0.315` for noisy versus other in this balanced sample.
- After a label-free linear removal of the six existing controls, scale-4 high-residual density retains SMD `-0.663` for quality versus lowpoly and `+1.184` for noisy versus other. Scale-4 lag-1 coherence retains `-0.450` and `+1.044`; largest-component residual SMD is `-0.196` and `+0.773`.
- In the name-trophy pair, scale-4 diagonal residual is about `.109/.110` for the good trophy versus `.151/.151` for lowpoly, and largest-component fraction is `.222` versus `.336`. Existing `render_gradient4_mean` is `.0886` versus `.0845`, so the directional block exposes a difference that the horizontal mean does not show for this pair.
- In the noisy snowman versus non-noisy badge pair, scale-4 diagonal residual is `.183/.181` versus `.0589/.0538`, vertical residual is `.1269` versus `.0561`, and largest-component fraction is `.476` versus `.344`. Existing `render_gradient4_mean` already differs `.229` versus `.147`; the directional block adds morphology rather than discovering the whole contrast.

There is observable morphology beyond the six existing mean controls in this selected, balanced diagnostic. The sample is small, label-stratified, and contains four deliberately chosen cases; 66 correlated features were described without multiplicity correction. These values establish a concrete feature family for a future split-isolated test, not generalization, a label rule, or a score gain.

The first extraction pass completed feature computation but stopped before `results.json` because of a serialization-only Python boolean typo. `train.log` retains that failure. The successful deterministic rerun used the same IDs and schema and produced the authoritative artifacts.
