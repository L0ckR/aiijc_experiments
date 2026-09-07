# Aligned SigLIP text-prior cosine screen

This fixed CPU screen tests 264 frozen cosine features from 44 aligned text prototypes across six SigLIP views. The primary comparator is 264 cosine values against deterministic random unit directions; `zero_aux` allocates the same 264-feature architecture with zeros. Each seed copies one fresh 1030-dimensional `FrozenViewHead` initialization to all three arms and uses the same fixed train order/RNG, B64 and eight epochs.

| Comparison | Seed42 score delta | Seed43 score delta | Seed42 / seed43 quality AP delta | Paired 95% CI |
|---|---:|---:|---:|---|
| Aligned text minus random directions | +0.340999 | -0.068381 | -0.005861 / -0.002616 | [-0.119179, +0.786880] / [-0.478322, +0.290320] |
| Aligned text minus zero aux | -0.098802 | -0.188961 | -0.026980 / -0.024609 | [-0.347028, +0.133353] / [-0.589643, +0.142276] |

Aligned text improves some individual defect F1 values but lowers quality AP in both seeds, is below the matched zero-aux control in both seeds, and has no stable primary score direction. It is not promoted. Mean descriptive scores: zero aux 13.567252, random 13.287062, aligned text 13.423371. The historical 766-geometry strong baseline remains a secondary reference because this experiment allocates a new 1030-dimensional graph.

Against zero aux, aligned text adds a small defect-score component of +0.022435 / +0.027951 for seeds42/43, while losing quality-score components -0.121236 / -0.216912. These are components of negative full models, not a defect-only expert.

The upstream label-free cache passed exact manifest-ID and finite checks, with all96-view image-space alignment minimum cosine .9999640584. Auxiliary standardization fitted only train1553; calibration500 fitted `optimize_quality_blend`; screen1021 was evaluation only. All raw calibration-plus-screen probabilities, binaries, models and conditional bootstraps are retained. Runtime was 43.173 CPU seconds with four threads.

[Experiment card](experiment.json), [configuration](config.json), [command](command.txt), [results](results.json), [raw predictions](predictions.npz).
