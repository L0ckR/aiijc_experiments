# Corrected seven-source gain decomposition

This is a post-hoc explanation of the fixed r02 binary predictions, not a new
score or a parameter search. Contributions use the official score weights:
10 for quality and defect support-proportional weights summing to 10.

| Target | Seed 42 contribution | Seed 43 contribution | Mean contribution |
| --- | ---: | ---: | ---: |
| quality | +.1455 | +.1039 | +.1247 |
| lowpoly | +.0388 | +.0178 | +.0283 |
| scale | +.0032 | +.0128 | +.0080 |
| open | +.0073 | +.0080 | +.0077 |
| abstract | +.0033 | +.0113 | +.0073 |
| artifacts | +.0065 | +.0043 | +.0054 |
| partial | +.0010 | +.0095 | +.0053 |
| set | +.0079 | +.0022 | +.0051 |
| noisy | −.0072 | +.0004 | −.0034 |
| simple | −.0083 | −.0002 | −.0043 |
| intersection | +.0015 | −.0029 | −.0007 |
| **Total** | **+.1995** | **+.1671** | **+.1833** |

Quality provides about 68% of the mean gain and is the main transfer risk.
The reliable defect signal is concentrated in lowpoly, with smaller consistent
gains in open, scale, abstract, artifacts, partial and set. Intersection and
simple should not be used to justify a new rule.

| Quality transition | Seed 42 | Seed 43 |
| --- | ---: | ---: |
| False-positive quality rows corrected | 65 | 95 |
| False-positive quality rows introduced | 149 | 119 |
| Net quality false positives | +84 | +24 |
| Quality true positives gained | 105 | 71 |
| Quality true positives lost | 23 | 33 |

Every quality false-positive row had at least one official defect. The actual
defects most represented among introduced versus corrected quality false
positives were lowpoly (52/20 and 40/28), simple (47/19 and 39/29), noisy
(39/18 and 33/23), open (22/6 and 18/8), then partial/set/artifacts. Introduced
rows also have more defects per row (1.56 versus 1.14 in seed42; 1.46 versus
1.20 in seed43). This explains why the learned quality output may help local
F1 while being fragile under OOF-to-test calibration drift.

The full-OOF refit has positive legacy ConvNeXt coefficients for the principal
defect gains: lowpoly uses runA .180 and runB .156; scale uses runA .158,
geometry .116 and runB .146; open uses runA .135 and runB .157. RunB is also
large for several error-prone labels (intersection .234, noisy .199, set .200,
simple .202, quality .280), so coefficients alone do not validate a quality
change. The next field experiment should preserve the seven-source defect
columns while holding quality to the exact LB-best SigLIP/DINO recipe, then
measure a split-isolated lowpoly/open/scale correction separately.
