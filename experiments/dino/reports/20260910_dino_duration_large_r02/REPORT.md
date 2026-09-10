# DINO duration r02: running

Two fixed six-epoch/cosine6 fits on train5461, cal500, held3003 against saved three-epoch/cosine3 controls. Exact warm heads and scaler reused; no optimizer resume. Duration and learning-rate schedule both change. Held data has development history.

Failed r01 stopped after its first update with no completed model or score. Two subsequent train-only replicas had identical initial state, inputs, RNG, all four logits and losses, but 45/76 gradient hashes differed. Maximum historical scalar norm difference2.861022949e-6. r02 changes only four scalar norm checks to fixed rtol1e-5/atol1e-6 and saves observed/reference/differences before enforcement. Sampled parameter/update and previous raw/binary replay checks remain unchanged. This engineering guard does not prove identical training trajectories or bound future metric drift.

Seven targeted CPU tests pass. Existing warm/scaler/order CPU preflight is reused with unchanged helpers and pinned inputs; runtime repeats lineage and actual-order checks.

Stop duration escalation if either full11 contrast is nonpositive. No intermediate epoch selection, seed selection or defect splice in the primary endpoint. No new metric/submission yet.

Actual local GPU launch verified: execsession44018, PID1244073. Seed42 initial norm guard passed, sampled parameter/update exact. Snapshot at192 successful updates,0 skipped. No completed model or score yet.
