# OCR residual screen r01

Completed matched frozen-SigLIP residual screen using four real Tesseract OCR aggregates on the fixed train1553/calibration500/screen1021 protocol. The zero arm receives identically shaped zero features and has matching initial weights.

Score deltas are **+0.009740** (seed42) and **+0.089072** (seed43), mean **+0.049406**. Quality AP is nondecreasing, but the predefined mean +.15 gate is not met. The OCR cache has 3074/3074 rows and is retained as a reusable artifact; this residual recipe is rejected.
