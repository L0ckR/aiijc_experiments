# PAQA quality transfer to original fold0 — prepared

This is a fixed transfer of the already fitted PAQA518 logistic head and its original calibration500 recipes. Before fold0 labels are loaded, the evaluator must reproduce the known 1,021-row raw probabilities within 1e-6 and the exact saved quality-blend binaries for both seeds. Fold0 then uses `.90 frozen selected SigLIP + .10 PAQA` as the all-11 quality source while defects come from exact SigLIP probabilities. No model, weight, threshold, alpha, or rule is fitted again.

The baseline is the frozen selected SigLIP head, not the stat10 production ensemble. Original fold0 has prior development use and is not independent validation. The fold0 feature hash placeholder must be replaced before central preregistration.
