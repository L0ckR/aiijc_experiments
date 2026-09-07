# Independent audit

Status: **PASS**. Replayed 3003 unique fold0 rows from saved predictions; the ID set exactly matches `fold == 0` in the 8964-row SigLIP cache.

- Seed 42: 13.305539826 → 13.353091817, Δ +0.047551991; quality F1 Δ +0.004755199; AP 0.708240540 → 0.697814521; 95% conditional bootstrap CI [-0.040176086, +0.149163830]. Quality confusion {'tp': 289, 'fp': 111, 'fn': 168} → {'tp': 289, 'fp': 105, 'fn': 168}. Defect binaries are exactly unchanged.
- Seed 43: 13.320462135 → 13.414940373, Δ +0.094478239; quality F1 Δ +0.009447824; AP 0.713065325 → 0.701596530; 95% conditional bootstrap CI [-0.033693588, +0.234159188]. Quality confusion {'tp': 297, 'fp': 133, 'fn': 160} → {'tp': 309, 'fp': 144, 'fn': 148}. Defect binaries are exactly unchanged.

Both point estimates are positive, but both conditional intervals cross zero and quality AP decreases. This reused fold0 result is development evidence only. The comparator is the selected frozen SigLIP head, not the stat10 production ensemble.
