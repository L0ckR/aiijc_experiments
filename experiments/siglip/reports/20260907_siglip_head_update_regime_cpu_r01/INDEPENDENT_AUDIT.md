# Independent audit

All four arm NPZ files have exact manifest IDs, exact `train.csv` labels, finite probabilities, and saved calibration parameters. Replaying calibration on the first 500 rows and evaluation on the last 1,021 reproduces every threshold, binary array, eleven metric and quality AP exactly.

Both regimes use microbatch 1, the same fixed example order, and the same RNG reset immediately after loading the shared warm state. Accumulation 4 performs 389 AdamW updates; its final window contains one row. Accumulation 64 performs 25 updates; its final window correctly contains 17 rows. Loss scaling uses the exact row count of each window.

The direct acc64-minus-acc4 score changes are **+0.184566** for seed 42 and **+0.027154** for seed 43. Both paired confidence intervals cross zero. The experiment changes accumulation, update count, optimizer trajectory, and the number of weight-decay applications together. It holds the forward/dropout microbatch at one, so it is an optimization-regime comparison rather than isolated evidence about batch size.

Seed 42 loads the exact saved depth-run warm checkpoint and reproduces its cached warm probabilities byte-for-byte. Seed 43 is a fresh matched reconstruction for this experiment, not historical `selected_43`: the historical warm runner used `shuffle=True` and generated a new order each epoch, while this runner creates one fixed permutation and repeats it for eight epochs. This does not invalidate the seed43 acc64-versus-acc4 comparison because both arms load the identical reconstructed warm state and use the identical subsequent order. It does prevent comparing the reconstructed seed43 warm score as an exact replay of historical `selected_43`.

All recorded input and runner source hashes remain unchanged.
