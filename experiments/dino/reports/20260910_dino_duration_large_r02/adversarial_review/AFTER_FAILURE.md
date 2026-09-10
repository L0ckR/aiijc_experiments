# Duration r02 failure: priority and recovery decision

2026-09-10. Independent read-only review of the terminal failure, saved first-update comparisons, completed warm-control report and the now completed shaded-residual report. No new held labels, probabilities or candidate scores were evaluated; no process or source was changed.

**Decision: support the short deterministic first-update diagnostic, but do not turn its PASS automatically into four new full GPU fits. The more direct next decision is the existing shaded-residual models' fixed frozen5890 CPU transfer check, after their independent audit.** This uses an already complete cache and tests an actual two-seed positive candidate at far lower cost. Neither the failed duration batch nor the diagnostic establishes a new score.

## What the failure establishes

`failure.json` records the first-update guard assertion. Seed42 completed4098 successful updates over six epochs in899.683447 seconds and saved a checkpoint with exact raw reload (`partial_results.json`, checkpoint SHA `02fd51cf3d8eaa50a07d2367e1032826c7d0cc26ac537eb2745f81c09c7878d9`). Seed43 stopped after its first update: block8 norm differed from the historical record by`1.6927719116210938e-5`, exceeding its fixed`1.3010701894760133e-5` allowance. The other three norms passed; sampled parameter identity and maximum update were exact (`depth4_seed43_first_update_comparison.json`).

There is one completed six-epoch model, **no completed two-seed duration experiment and no calibrated duration score**. The `running` progress/report entries are stale compared with the failure artifact and parent-observed exit1/process absence. Preserve the seed42 model and failure evidence; do not score that surviving seed to decide whether another retry is attractive. Exceeding this metadata guard is not itself evidence of model-quality degradation, a useful duration effect, or large numerical error throughout the gradients. The earlier observed backward nonreproducibility remains relevant, but this record alone does not isolate a specific backend cause.

## Strongest objection to immediate four-fit replacement

The proposed new contemporary3-vs6-epoch pair on two seeds is scientifically cleaner than comparing only deterministic six-epoch candidates against historical non-deterministic three-epoch controls. Nevertheless, its cost buys the same unproven duration-plus-cosine hypothesis. From the actual earlier three-epoch runtimes449.293/485.445 seconds, four such3/6 fits imply about2804 seconds (**46.7 minutes**) of training, before inference, audits and any slowdown from the changed deterministic backend. Existing debugging time and the completed seed42 run are sunk costs, not reasons to allocate another hour.

The now completed saved-warm control is useful new evidence: warm scores12.957885/13.183428 are below existing last4 by`0.309593/0.184800`, and its independent audit reports PASS (`20260910_dino_large_warm_control_r01/REPORT.md` and `independent_audit/results.json`). This supports the existing adaptation recipe relative to those cached warm heads. It still does not demonstrate that doubling duration helps, and cached versus image-forward numerical paths differ. Earlier larger-training-regime gains also changed row count and preprocessing together. None of these observations makes four automatic duration fits the highest-value immediate action.

## A more direct bounded next step is available now

The actual shaded residual finished all four fits in80.98 seconds. On the reused1021 screen, full11 deltas versus the exactly reproduced historical sham are`+0.501040/+0.181528`; quality-F1 deltas are`+0.043591/+0.002722`, and weighted-defect-F1 deltas`+0.006513/+0.015431` (`20260910_shaded_clip_residual_r01/output/results.json`). This is stronger candidate-specific evidence than a training-duration extrapolation, although it is not yet transfer or production evidence. The independently audited status of these shaded outputs must not be assumed from the producer's self-replay.

Complete the assigned independent shaded audit, then freeze and evaluate **all four existing checkpoints/recipes** on canonical5890 without retraining or re-thresholding. Full8964 shadedCLIP, DINO and SigLIP caches already exist, so this requires no new GPU extraction. Preserve both seeds and both arms; report full11, quality/defect contributions and conditional uncertainty. A failed transfer stops that residual recipe; a successful transfer creates a more informative next allocation decision. This recommendation does not promote the screen result or ask for another search.

## Scope of the deterministic diagnostic and any later retry

The proposed train-only two-seed/two-replica first-update probe is reasonable. Enable strict deterministic algorithms and any required CUDA environment settings **before CUDA initialization**, use the unchanged saved warm/pretrained/scaler/order contracts, and record actual inputs, initial states, RNG, logits/losses, full gradient equality and post-update model equality. Do not compare it to held outcomes or widen the failed historical norm allowance again. A PASS proves this probe's observed repeatability, not every operation/shape in a later six-epoch run or a useful score change.

If a later decision still allocates budget to duration, use new same-regime contemporaneous three- and six-epoch controls on both seeds, with strict deterministic execution on all arms. Do not splice the old seed42 checkpoint into that new comparison, call it an optimizer resume, or mix deterministic/non-deterministic sides and attribute the difference solely to duration. Freeze the entire four-arm design and final endpoints before results; retain the previous stop condition of no further duration escalation if either paired full11 delta is non-positive. Conditional intervals and exact replay do not eliminate the reused-fold selection history.

No further diagnostic cycle is requested here. The short runtime probe and the already justified shaded transfer can proceed in parallel; the expensive four-fit decision should follow the information they provide rather than their mere completion.
