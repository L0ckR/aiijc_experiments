Quality formula is alpha*p_quality +(1-alpha)*no_defect(raw10), thresholded at saved quality threshold. no_defect is product(1-p_j) or1-max(p_j). The10 binary defect thresholds do NOT enter this formula.

Four fixed factors use depth4/depth12 sources: raw quality, all10raw defects, alpha+rule jointly, quality threshold. Enumerate all16 combinations for every row and report counts/margins only on existing lost-good cohorts90/118. No single order is privileged: combinations expose interactions, not additive causal attribution. Save per-ID raw qualities, all16 adjusted values/margins/bits, both no-defect functions, and every defect raw probability plus allfour probability-source/threshold-source decisions. All10 defect summaries kept in canonical order. No metric optimization, ranking, model selection, candidate or refit.

Endpoints must reproduce every saved finalbinary on5890 before labels are read for membership. Labels only identify previously reported true-good loss cohorts; no unseen labels introduced. Outcome-selection and historical data reuse mean these are descriptive algebraic counterfactuals, not causal effects or validation scores.

CPU tests verify exact block-calibration endpoints, no influence from defect binary thresholds, and alpha1 independence from defects.
