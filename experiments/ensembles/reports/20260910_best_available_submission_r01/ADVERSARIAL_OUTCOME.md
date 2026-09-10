# Adversarial outcome: retain the best audited submission

2026-09-10. Read the completed [primary results](output/results.json). No new ML, calibration, threshold search, or export was performed by this reviewer. Reported execution is completed in1.026s, with the reviewed runner SHA `ee555d337f188a75e9503483bd085ba1782fd630393c37cb2734e33c3449a753` and bound config SHA `2c6c0320e92db7818a2bd1b1d121280a5adb224136f8a86e9f68a68776fcd9a5`.

**Decision: accept retaining the existing full-refit Stack7 CSV. No candidate from this screen justifies replacing it.** Preserve the modest positive full11 KD additions as a future finding; do not relabel all alternatives as negative and do not promote the best-looking seed after the fact.

## What the fixed comparison found

All values below are deltas to actual Stack7 on the same reused outer0 held3003, whose score is **13.979424**. This is not the pooled8964 score14.252818 and not the leaderboard score14.59367.

| Fixed20% addition | Seed42 delta | Seed43 delta |
|---|---:|---:|
| Original KD, full11 |+0.022797|+0.138456|
| Adapted KD, full11 |+0.017228|+0.070598|
| Original KD, all10 defects only |−0.031237|−0.015254|
| Adapted KD, all10 defects only — primary |−0.029230|−0.044676|
| DINO last4/3epochs, defects only |−0.089953|−0.045777|
| DINO all12/3epochs, defects only |−0.066601|−0.046002|
| DINO last4/6epochs, defects only |−0.140238|−0.103329|

All ten defect-only alternatives lose to actual Stack7. Final Stack7 quality is fixed in these alternatives, so these are direct losses in the support-weighted defect contribution. The positive standalone DINO depth/duration findings therefore did not establish an additive defect benefit here.

DINO also loses in all six comparisons against the matched cal157 Stack7 control. Recalibrating Stack7 itself on157 changes score by−0.042260, so it was necessary to keep both baselines. Losses to both controls cannot be dismissed simply as comparing157 calibration rows against1985. Cal157 remains too limited for automatic promotion, irrespective of uncertainty; no rescue weights or defect subsets follow.

## Keep the small positive finding precisely

The full11 KD mixtures improve point estimates in both seeds. Adapted KD gives **+0.017228/+0.070598**, conditional95%CI **[−0.148809,+0.189836]/[−0.084508,+0.234905]**. Original KD gives **+0.022797/+0.138456**, CI **[−0.125472,+0.171873]/[−0.004225,+0.290063]**. Every interval includes0.

Adapted-minus-original full11 effects are **−0.005569/−0.067857**. Thus this screen does not show that adaptation supplied the beneficial increment. The limited positive finding is that the fixed full11 KD mixture can improve the held working-point score, with uncertain transfer. Its quality gains outweigh defect losses: adapted quality contributes+0.046458/+0.115274 while defects contribute−0.029230/−0.044676. The result must not be described as successful complementary defect learning.

This supports retaining the full11 mixtures, source controls, predictions and calibration recipes as research evidence. It does not support choosing originalKD seed43 because its displayed score is highest, switching the declared primary from defects-only to full11, or constructing a new test CSV by cherry-picking outputs. The experiment used one repeatedly examined development fold; conditional bootstrap does not account for the history of hypothesis selection.

## Provenance and delivery decision

The preflight order-binding concern is addressed by the pinned parent results/splits and historical independent lineage audit, together with this run's exact original full-cal recipe and held-binary replay. This outcome review relies on that bound evidence; it does not claim to have independently rerun every parent model or completed a new full numerical audit.

The best deliverable remains `experiments/ensembles/reports/20260909_stack7_full_refit_r01/submission.csv`, with verified SHA256 **`b158856d899c637cff7728d6ef8c53b9941af14b670ada1d134fb4ab3a33dab3`**, associated with user-reported LB **14.59367**. Re-exporting the same bytes into this delivery run is appropriate; describe it as the existing best audited model after checking the recent additions, not as a newly improved model.

No additional long training, revised blend search, or uncertain new export is necessary to complete the user's request with the best currently supported submission.
