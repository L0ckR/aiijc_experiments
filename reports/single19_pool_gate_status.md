# Attention pool + last4: confirmation gate failed

Matched fold0, one executed epoch with scheduler horizon 3: pool **13.995873962**, replay **14.205722283**; delta **−0.209848321**, paired 95% CI **[−0.436937306, +0.010411098]**. Quality AP **0.791275167** vs **0.794043420** (−0.002768253). The CI includes zero, so this is failed replication, not conclusive evidence of harm.

Fold1 previously improved by +0.144786642 [ +0.027207350, +0.275689744 ], with quality AP +0.001707942. The predeclared fold0 criterion required a positive matched score delta and nondeclining quality AP; both fail. Do not promote pool+last4 as a reproducible improvement or expand this recipe.

Fold0 weighted score loss splits into quality −0.146067754 and defects −0.063780567. Historical best-of-three is a secondary, asymmetric control: delta −0.292195723 [−0.526371552, −0.046789642]. Primary replay has identical config except pool trainability/output and identical epoch budget.

Immutable evidence: `reports/single19_pool_fold0_matched_independent/` (OOF/history/config SHA verified; quality AP independently recalculated). Independent final classification: `reports/single19_pool_final_gate_independent.json`. Calibration protocol unchanged; reused development folds do not provide untouched generalization evidence.

Already authorized pool-only, patch+pool and true512 experiments answer different bounded questions; this result does not substitute for their matched controls. Original launch record preserved in `reports/single19_pool_gate_launch_snapshot.md`.
