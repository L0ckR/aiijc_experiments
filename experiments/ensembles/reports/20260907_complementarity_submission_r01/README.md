# Seven-source complementarity candidate

This local candidate combines current SigLIP, DINO and stat predictors with
the historical ConvNeXt base, runA, geometry and runB sources. All OOF sources
cover the 8,964 training IDs; all inference sources cover the same ordered 669
test IDs and canonical target order. The source audit records SHA-256 hashes,
per-target OOF/test probability means, and known model-identity caveats.

The controlling screen is `20260907_strong_complementarity_r02`. With exact
stat10 semantics for the fixed baseline—quality from .5 SigLIP + .5 DINO and
defects from .45 SigLIP + .45 DINO + .1 stat—the seven-source C=.1 logistic
blend scored 14.479187 and 14.476178 versus 14.279704 and 14.309066. Its
increment over a matched three-source C=.1 logistic blend was +.148939 and
+.154858 across the two cross-calibrated seeds.

The refit uses all OOF rows only for the 11 same-label models. Calibration is
transferred without optimizing on all labels: the thresholds are the mean of
six inner-calibration vectors, alpha is their median (.75), and `product` is a
declared lexical tie-break for a 3–3 product/max split. The CSV passed the
platform schema validator and was not uploaded.

This is not an LB claim. Full-refit inference sources differ from their OOF
counterparts and their test-minus-OOF probability means shift by as much as
.05807 (SigLIP) and .04547 (DINO). The rejected earlier three-source refit
also shows that a local learned-stack gain need not transfer.
