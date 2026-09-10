# Pre-execution review and decisions

Astra adversarial review accepted: linear constrained selector, zero initialization, expected expert BCE, hard primary/soft secondary, analytical best single-expert reference, exact Stack7 defects, own-dev OOF only, no use of old binary oracle as achievable bound. The same2468-dimensional layer is used for all arms with zeroed inputs after shared own-dev normalization; this is equivalent to bias-only/77-input/full affine maps.

Fixed raw87 nonfinite values are zero-filled before own-dev median/std scaling, following the prior raw-feature convention. Constant scales below1e-6 become1. SigLIP context is the original unsupervised frozen six-view mean. No held feature selection, calibration grid or endpoint selection.

Root caught and corrected draft config-schema mismatch, float32 rounding of selected source probabilities, and pooled AP computed from placeholder zero scores before any ML. A float32 identical-expert test was corrected to test exact equality of relative gradients rather than absolute softmax roundoff; the invariant is no change in expert preference. Soft summation is clamped to the convex hull only for floating-point roundoff. Final source review by Sol found no blocking issue; its optional pre-held persisted-artifact hash gate was accepted.

Model fits have not started at creation of this review; exact execution binding is separate.
