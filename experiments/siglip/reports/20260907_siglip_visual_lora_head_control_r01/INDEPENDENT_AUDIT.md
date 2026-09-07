# Independent audit

The reloaded warm model reproduces the depth-run warm probabilities with exact zero maximum difference, exact IDs and exact labels. Replaying saved calibration parameters reproduces warm score **13.669082** and head-only score **13.530833**.

The checkpoint records exactly 389 optimizer updates, the pinned warm checkpoint hash matches, and every runtime source hash remains unchanged. Saved labels in both NPZ files exactly match `train.csv`; backbone trainable parameter count is zero.

The extra head-only epoch changes score by **−0.138249** versus warm. Head-only is **−0.016568** versus last4 and **+0.205351** versus all. Therefore the extra head epoch does not explain an improvement over warm: it hurts locally. Last4 is nearly reproduced by head-only, while all-depth LoRA is materially worse than head-only on this reused development screen. This is not independent validation.
