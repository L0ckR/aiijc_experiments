# DINO duration r02: failed before second fit

Two fixed six-epoch/cosine6 fits on train5461, cal500, held3003 against saved three-epoch/cosine3 controls. Exact warm heads and scaler reused; no optimizer resume. Duration and learning-rate schedule both change. Held data has development history.

Failed r01 stopped after its first update with no completed model or score. Two subsequent train-only replicas had identical initial state, inputs, RNG, all four logits and losses, but 45/76 gradient hashes differed. Maximum historical scalar norm difference2.861022949e-6. r02 changes only four scalar norm checks to fixed rtol1e-5/atol1e-6 and saves observed/reference/differences before enforcement. Sampled parameter/update and previous raw/binary replay checks remain unchanged. This engineering guard does not prove identical training trajectories or bound future metric drift.

Seven targeted CPU tests pass. Existing warm/scaler/order CPU preflight is reused with unchanged helpers and pinned inputs; runtime repeats lineage and actual-order checks.

Stop duration escalation if either full11 contrast is nonpositive. No intermediate epoch selection, seed selection or defect splice in the primary endpoint. No new metric/submission yet.

Actual terminal outcome: execsession44018 exited1 and PID1244073 is absent. Seed42 completed6 epochs with4098 successful updates and0 skipped in899.683447s; saved checkpoint and raw reload matched exactly. Seed43 stopped on its first update: block8 norm difference1.6927719116e-5 exceeded the fixed1.3010701895e-5 allowance. The sampled parameter and update magnitude matched. [Failure](failure.json) and [partial model record](partial_results.json) are preserved.

No calibration or heldout metrics were computed. The single completed seed is not scored or selected after paired failure. The historical live snapshot/progress file is not evidence of a currently running job. [Independent critic](adversarial_review/AFTER_FAILURE.md) recommends the bounded deterministic probe and cheap shaded transfer before considering more GPU fits.
