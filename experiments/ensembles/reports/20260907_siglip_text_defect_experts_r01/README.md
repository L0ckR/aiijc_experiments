# Aligned-text defect experts against strong selected SigLIP

This no-training decomposition freezes each selected-SigLIP quality binary exactly and changes only the ten defect probabilities. Defect thresholds fit calibration500 only. The primary reference is selected SigLIP, not the weaker text-screen zero-aux graph.

| Recipe | Seed42 score delta | Seed43 score delta | Seed42 / seed43 defect F1 delta |
|---|---:|---:|---:|
| Replace all ten defects with aligned text | -0.119707 | +0.089727 | -0.011971 / +0.008973 |
| Fixed .75 strong + .25 text defects | -0.073812 | +0.032011 | -0.007381 / +0.003201 |
| Per-label calibration-only weights | -0.065557 | +0.089376 | -0.006556 / +0.008938 |

Quality F1 delta is exactly zero in every row. Every nonzero paired screen-bootstrap interval includes zero, including the two seed43 positive replace/C results. The text defect signal therefore does not persist stably against the strong baseline and is not promoted.

Per-label calibration selections and each label's F1, AP, support, and weighted score contribution are retained in [results.json](results.json). Those seed43 positive labels are descriptive only: weights were selected on calibration500, this screen was reused, and two seeds are fixed model instances rather than independent datasets. The matched zero-aux replacement is included only to separate the earlier weak-control observation; it is not a competing baseline.

One post-hoc label signal does repeat in the fixed `.25` blend: `set` contributes +0.006304 / +0.006048 score units and has AP deltas +0.001619 / +0.003167 in seeds42/43. The all-text `noisy` and `partial` defect contributions are positive in both seeds (+0.005275 / +0.028890 and +0.002804 / +0.001386), although their AP changes are mixed. These are hypotheses for a future untouched-object evaluation, not labels selected from the screen or a deployable expert.

[Experiment card](experiment.json), [configuration](config.json), [command](command.txt), [results](results.json), [raw predictions](predictions.npz).
