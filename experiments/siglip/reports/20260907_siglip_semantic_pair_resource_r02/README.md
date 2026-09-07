# Corrected SigLIP semantic quality-pair resource

Completed CPU resource build; no model training, calibration, or score. The fixed 1,553-row training population contains 234 good anchors and 389 sole-lowpoly/simple negatives (134 lowpoly, 255 simple). Each negative has one correctly cosine-nearest good and one deterministic random-good control (seed 20260907).

The matched cosine quantiles min/p10/median/p90/max are .66252/.77774/.86380/.91349/.94741, versus .43198/.62849/.72862/.82038/.90697 for random anchors. Matched pairing uses 101 unique good anchors; random pairing uses 192. Repeated anchors are expected and must be sampled by negative pair, not deduplicated.

r01 is invalid and preserved separately: its normalization statement was unreachable for valid inputs, producing unnormalized dot products. r02 explicitly normalizes all rows, asserts unit norm and cosine range, and preserves the intended fixed train-only protocol.
