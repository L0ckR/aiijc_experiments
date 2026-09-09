# Full-triangle matched head r01

Two fixed CatBoost MultiLogloss fits replaced only the 127 nonlocal `tri_*` distribution measurements in the canonical 487-stat matrix. The 357 local fields, three legacy indicators, 321 other assembled inputs, and raw-v2-derived 766-column model mask remained fixed. Candidate medians used train1553 only; calibration used cal500 only.

The four prior controls were loaded from their saved CBM/preprocessing artifacts. Raw calibration and screen probabilities replayed with maximum absolute difference 0, and saved binaries and screen scores replayed exactly.

## Results

| seed | score | Δ vs raw-v2 | Δ vs canonical-v2 | raw quality AP | reconciled quality AP | Δ reconciled AP vs canonical |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 11.874509 | -0.528697 | -0.042938 | 0.626839 | 0.626839 | -0.009342 |
| 43 | 12.055390 | -0.023085 | +0.151911 | 0.627392 | 0.614257 | -0.012586 |

The score sign against canonical-v2 disagrees by seed, while reconciled quality AP is lower in both seeds. The defect-score component is positive versus canonical in both seeds (+0.051853 and +0.065295) but mixed versus raw-v2 (−0.066385 and +0.023482); this screen observation is retained without ensemble selection. Relative to raw-v2, total score is lower in both seeds. This is a resource-matched development ablation, not independent validation or a production replacement.

Primary results: `evaluation/results.json` (SHA-256 `75ef33108f8ece9443f42b1ed2a47dc589babbb2f5da314e8481150444e8cadd`). Candidate prediction archive: `evaluation/predictions.npz` (SHA-256 `10d221e952bf1e2ae1f631231496800ab5d63496ff3190c8ab3eb99ae97ad016`).
