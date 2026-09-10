# Independent extended quality audit

**Status: PASS.** All six AP/F1/confusion records reproduced exactly on the 5,890-row complement (901 positives, 4,989 negatives), and every splice retained the original ten defect binaries exactly.

Quality-only score deltas:

- Seed 42: uniform versus depth4 +0.116178, CI [−0.075668, 0.303940]; `good_x2` versus uniform −0.222757, CI [−0.398984, −0.049723]; `rare_good` versus uniform −0.030722, CI [−0.097682, 0.036975].
- Seed 43: uniform versus depth4 +0.226148, CI [0.023149, 0.438036]; `good_x2` versus uniform −0.027620, CI [−0.114576, 0.063411]; `rare_good` versus uniform +0.064613, CI [−0.045045, 0.172928].

The matched weighting interventions remain mixed or negative across seeds. Uniform improves over the external depth4 quality binary in both point estimates, but only seed 43's conditional interval excludes zero. These are fixed saved endpoints on reused labels; no fitting, recalibration, selection, or leaderboard comparison was performed.
