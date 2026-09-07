# Independent audit

All four NPZ files contain finite 1,521×11 probabilities and exact saved labels. Re-running `optimize_quality_blend` on the first 500 rows reproduces every alpha, rule and threshold exactly; applying them to the last 1,021 rows reproduces all eleven-label metrics and binaries. Quality AP also matches both seeds.

Top8 versus matched zero changes score by **+0.155596** for seed 42, CI95 [−0.023633, 0.370584], and **−0.262872** for seed 43, CI95 [−0.593336, 0.030251]. The mean is −0.053638. Bootstrap draws and intervals replay exactly from the recorded seed. This is inconsistent and does not support promotion, although quality AP rises by +0.007785/+0.006005.

The actual occupancy cache is finite and lies in [0,1]. Every object has at least 16 valid foreground cells, so no observed row uses the `<8` or empty fallback. The implementation takes eight foreground-masked cell logits independently for each label, averages them, and adds the residual. In the zero control, dense and occupancy are zero; XY/view tensors remain allocated, but the zero occupancy mask removes every cell logit. Only the sample-independent residual bias remains. Thus it is a parameterized bias control rather than literal branch removal.
