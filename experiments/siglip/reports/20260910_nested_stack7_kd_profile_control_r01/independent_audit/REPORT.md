# Independent completion audit

The registered CPU audit passed in 28.52 seconds. All six checkpoint raw replays and frozen binaries matched exactly, as did the independently reconstructed seeded profile maps. True KD minus profile-permuted KD was +0.810939 for seed 42 (95% CI +0.658437 to +0.966463) and +0.600628 for seed 43 (+0.450932 to +0.757210). Profile-permuted KD minus hard training was -0.162443 for seed 42 (-0.318974 to -0.005501) and -0.096321 for seed 43 (-0.244689 to +0.052789). Each interval uses 2,000 paired replicates stratified by outer fold.

This control retains exact full-11 label-profile supervision, and the outer folds are reused development data. It isolates teacher row correspondence within each profile rather than removing profile information.
