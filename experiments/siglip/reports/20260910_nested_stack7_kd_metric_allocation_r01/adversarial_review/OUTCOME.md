# Adversarial outcome and root response

2026-09-10. Reviewer `adversarial_experiment_critic`, GPT-6 Astra, read the primary result after all six fits completed. No model execution or recalibration by the critic. Completion audit remains pending at review time.

The critic supports preserving the small positive pooled score deltas +0.016104/+0.046055 without a submission, parameter grid or GPU continuation. Both paired intervals includezero and outer-fold effects are heterogeneous. Raw quality AP improves in all six outer/seed comparisons; calling the weighting experiment useless would discard real partial evidence.

Quality F1 is mixed. Seed42 loses56 true good predictions while removing105 false positives; seed43 gains25 true good predictions and adds49 false positives. Intersection and scale both lose raw AP and F1. These details prevent interpreting the weighted-defect gain as universal improvement or claiming that good-example coverage was uniformly repaired.

Root accepts these objections and the proposed restrained decision. Preserve every artifact, report the primary pooled result and per-label costs, and await independent replay/metric verification. No outcome-selected rescue or promotion follows.
