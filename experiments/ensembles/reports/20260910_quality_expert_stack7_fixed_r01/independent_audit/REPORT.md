# Independent audit

**Status: PASS.** Canonical IDs/labels, the full 8,964-row stack7 score (14.252818), the 5,890-row baseline (14.056811), all six scores/confusion tables, and all ten frozen defect columns replayed exactly.

Every quality replacement is negative versus the matched stack7 subset. Uniform changes seed 42 by −0.338568 (95% CI [−0.551464, −0.107460]) and seed 43 by −0.344950 (CI [−0.567252, −0.114071]). For seed 42 it gains 14 quality TP but adds 120 FP. The other four replacements range from −0.561324 to −0.280336, with all reported conditional intervals below zero.

This rejects direct replacement by these small quality heads on the reused fixed cohort. It does not evaluate an outer-fold-trained quality expert or a learned blend.
