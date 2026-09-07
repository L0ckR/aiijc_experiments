# Independent audit

All three NPZ files have exact IDs and `train.csv` labels. Re-running `optimize_quality_blend` on calibration rows 0–499 and applying it only to screen rows 500–1520 reproduces every saved threshold and metric: warm **13.669082**, last4 **13.400992**, all **13.451164**. Quality AP also replays.

Both adapted arms contain 1,553 one-row microsteps, 25 optimizer updates, and a correctly normalized final accumulation window of 17 rows. Their train-order hash is identical. Every source hash recorded at execution, including the original runner and LoRA helper, remains unchanged.

The advance gate is correctly false. All is −0.217919 versus warm and +0.050171 versus last4; its quality AP is below both. The conservative update regime did not rescue visual LoRA on this reused screen.
