# Independent completion audit

Verdict: **PASS**. The frozen `FrozenViewHeadV2` checkpoints for seeds 42 and 43 reproduced all 3503 probabilities and calibrated int8 binaries exactly on CPU with batch size 64. The audit used the saved float16 DINO cache cast directly to float32 without feature normalization, applied the saved train5461 preprocessing, independently refit both calibration500 recipes, and matched manual held3003 F1, counts, score, raw AP, and reconciled AP.

Warm scores were 12.957885 for seed 42 and 13.183428 for seed 43. Conditional paired 2000-replicate score-difference intervals (`warm − saved image fine-tune`) were:

- seed 42 vs last4: −0.309593; 95% CI [−0.589542, −0.057560]
- seed 42 vs all12: −0.544756; 95% CI [−0.856265, −0.241105]
- seed 43 vs last4: −0.184800; 95% CI [−0.425520, 0.056998]
- seed 43 vs all12: −0.100998; 95% CI [−0.360590, 0.157826]

These intervals condition on the fixed held rows and saved predictions. The warm cached-head and image fine-tuned models use different numerical paths and model updates, so the comparisons do not isolate a causal fine-tuning effect. The held rows also have development history; this audit makes no promotion claim.
