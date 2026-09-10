# Independent factorial diagnostic audit

**PASS.** All four saved 5890-row model endpoints reconstruct exactly under their original v2 calibration before cohort labels are used. Factor bits are implemented in the declared order: raw quality, raw ten-defect vector, quality alpha/rule, and quality threshold; zero selects depth4 and one selects depth12. Consequently `0000` exactly equals the saved depth4 quality binary and `1111` exactly equals depth12.

The fixed lost-good cohorts replay as 90 rows for seed42 and 118 for seed43. All sixteen factorial counts replay exactly from source probabilities and recipes. Endpoint counts are necessarily 90/118 for `0000` and zero for `1111` because the cohort is defined by those endpoints. Intermediate counts are algebraic substitutions with interacting factors, not additive or causal attributions and not candidate calibration recipes.

The reported raw-defect changes use canonical ten-label order. Defect binary transitions use each endpoint model's own thresholds, while quality consistency consumes raw defect probabilities. The report distinguishes these correctly and makes no competition-score or promotion claim.
