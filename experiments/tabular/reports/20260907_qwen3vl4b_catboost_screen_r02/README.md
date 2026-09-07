# Qwen3-VL4B versus contact-sheet Qwen2 CatBoost

The Qwen2 and geometry controls exactly replayed the historical contact-sheet run: every raw probability had max absolute difference zero and every binary decision was exact for seeds 42 and 43. This makes the following comparison matched for the fixed CatBoost screen.

| Seed | Contact-sheet Qwen2 + geometry | Qwen3 + geometry | Score delta | Quality F1 delta | Defect F1 delta | Quality AP delta |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 12.795797 | 12.367707 | -0.428090 | -0.043680 | +0.000871 | -0.012549 |
| 43 | 12.939533 | 12.423723 | -0.515811 | -0.037875 | -0.013706 | -0.021946 |

Qwen3 is lower on score and quality AP in both fixed seeds. Its small seed42 defect-F1 increase does not offset the quality loss, so it is not promoted and no strong-SigLIP quality-frozen defect splice is run. The wider Qwen3 arm has 8446 features versus 5374 for Qwen2; `rsm=1.0` remained fixed, so this is a frozen-modality comparison rather than an equal-width control.

The predecessor r01 stopped after discovering it used six-view Qwen2 instead of the required contact-sheet source. Its partial outputs are preserved as invalid protocol evidence; r02 is the valid fresh run.
