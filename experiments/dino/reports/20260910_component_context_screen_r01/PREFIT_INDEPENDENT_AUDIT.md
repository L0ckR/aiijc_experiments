# Independent pre-fit source audit

**PASS** for the pinned configuration (`634dad80…` runner, `8b1a8321…` config); no material blocker found.

The full path uses exactly the manifest train/calibration/screen partition (1553/500/1021). Labels used by optimization are restricted to the 1553 training IDs. Geometry uses the saved 766-column preprocessing whose `fit_ids_sha256` must equal those training IDs. Calibration is fit only on the 500 calibration rows after final-epoch raw predictions have been saved; screen labels are opened afterward.

The two arms share initial state, RNG reset, dropout stream, batch order, optimizer schedule, organizer descriptors, geometry, relation tensors, `slot_valid`, and `visual_valid`. The sole arm input difference is `control_tokens` versus `candidate_tokens`. Invisible visual slots are excluded from transformer attention in both arms, while real but invisible geometry remains available through the identical relation summary. Checkpoints save preprocessing, fit IDs, seed, arm, update count and initial-state hash, and predictions are required to replay exactly after reload.

The model is a new joint architecture trained from matched random initialization. It is comparable between its two arms but is not an exact replay of the historical frozen DINO head. The reused 1021-row screen is development evidence.
