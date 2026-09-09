# Independent source-review addendum

The pinned extended run has a valid current configuration: four entries correspond to seeds 42/43 and depths 4/12, and their checkpoint and calibration inputs are hash-pinned. Prediction is label-blind, each model must reproduce 16 known screen rows within `1e-6` and exact calibrated binaries, and all 5890 predictions are hash-frozen before evaluation opens labels. Fixed splices preserve final quality and every unselected column.

A defensive schema gap remains in the immutable executed runner: it does not explicitly require the ordered set `{(42,4),(42,12),(43,4),(43,12)}` or compare checkpoint `seed`/`depth` metadata to each config entry. The actual pinned entries were independently checked and are correct, so this does not invalidate this execution. Future versions should fail closed on those two conditions.
