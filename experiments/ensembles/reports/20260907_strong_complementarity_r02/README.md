# Corrected strong complementarity screen

The exact stat10-semantics baseline uses quality=.5 SigLIP+.5 DINO and
defects=.45 SigLIP+.45 DINO+.1 stat. Seven-source same-label logistic C=.1
improves it by +.199483 and +.167111 across the two descriptive cross-calibrated
seeds. The matched seven-minus-three-source logistic increment is +.148939 and
+.154858, so the legacy ConvNeXt family drives the measured difference rather
than the switch from fixed blending to logistic stacking alone.

See [the gain breakdown](analysis_gain_breakdown.md) and
`analysis_gain_breakdown.json` for official-score-weight decomposition, quality
transition errors, and full-refit coefficient context. This remains descriptive
because the base prediction histories are not nested independent validation.
