# Outer-nested stack and quality r02

The strict downstream run completed on all 8,964 rows. Every supervised base, meta, Platt and calibration stage excludes outer-held; development is separated from calibration before any fit. An independent audit replayed all recipes, thresholds, binaries and scores and checked all 39 saved model artifacts and their ID lineage.

The protocol-matched baseline scores **13.095062**. Same-label stacking scores **13.247124**, delta **+0.152063**, conditional bootstrap95% **[0.027967, 0.275600]**. Cross-label scores **13.195227**, delta **+0.100166 [-0.049740, 0.248990]**. Quality-only alternatives all underperform baseline: direct −0.172731; raw product/max −0.516591/−0.648131; Platt product/max −0.504642/−0.874660; defect LR −1.250468; learned quality −0.060410.

This is a new honest three-source downstream repeat on frozen label-free SigLIP/DINO embeddings and fixed raw geometry. It is not an exact historical seven-source reconstruction, an external test, or an LB claim. Conditional bootstrap holds fitted models fixed.
