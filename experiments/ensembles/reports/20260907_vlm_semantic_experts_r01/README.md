# Posthoc semantic experts with quality fixed

Abstract, partial, set and simple were selected from prior development-screen AP improvements. This evaluates all four singles, all six pairs and the all-four combination. Thresholds use only calibration500. All untouched defect decisions and consistency-adjusted quality remain exactly equal to each control. This is a posthoc development ablation, not independent validation.

| Control | Replaced labels | Delta seed42 | Delta seed43 | Mean |
|---|---|---:|---:|---:|
|zero|abstract|+0.025346|+0.015055|+0.020201|
|zero|partial|+0.020994|+0.028023|+0.024509|
|zero|set|+0.011648|-0.034611|-0.011481|
|zero|simple|+0.002900|+0.019312|+0.011106|
|zero|abstract+partial|+0.046341|+0.043079|+0.044710|
|zero|abstract+set|+0.036994|-0.019555|+0.008719|
|zero|abstract+simple|+0.028246|+0.034368|+0.031307|
|zero|partial+set|+0.032642|-0.006587|+0.013027|
|zero|partial+simple|+0.023894|+0.047336|+0.035615|
|zero|set+simple|+0.014548|-0.015298|-0.000375|
|zero|abstract+partial+set+simple|+0.060888|+0.027780|+0.044334|
|baseline|abstract|+0.037246|+0.006306|+0.021776|
|baseline|partial|+0.011432|+0.022255|+0.016843|
|baseline|set|+0.023813|+0.016987|+0.020400|
|baseline|simple|-0.023174|-0.009440|-0.016307|
|baseline|abstract+partial|+0.048678|+0.028562|+0.038620|
|baseline|abstract+set|+0.061059|+0.023293|+0.042176|
|baseline|abstract+simple|+0.014073|-0.003134|+0.005469|
|baseline|partial+set|+0.035245|+0.039242|+0.037244|
|baseline|partial+simple|-0.011742|+0.012815|+0.000537|
|baseline|set+simple|+0.000639|+0.007547|+0.004093|
|baseline|abstract+partial+set+simple|+0.049317|+0.036109|+0.042713|

The fixed all-four replacement improves both seeds against matched zero (+.060888/+.027780) and original baseline (+.049317/+.036109). These small effects are preserved as development candidates; they do not establish a large gain or a leaderboard improvement.

baseline arm is current metric-weighted-loss FrozenViewHead, score13.325875/13.619748; not historical BCE13.625639/13.546130. Matchedzero is expanded VLM-conditioning zero arm.

All44 binary prediction arrays are saved with screen IDs and labels; individual candidate probabilities and calibration inputs remain in the source head report. No new GPU extraction, training, or submission occurred.
