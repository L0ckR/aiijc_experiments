# Fixed quality-component diagnostic

Completed. All5890 final saved binaries for each of four models were exactly reconstructed before labels were read. No fitting, threshold search, candidate selection or competition score computed. Cohorts are the previously observed true-good losses:90 for seed42 and118 for seed43.

Bits in each key select old(depth4)=0 or new(depth12)=1 for: raw quality, raw10defects, (alpha,rule), quality threshold. Entries count objects still predicted good within each lost cohort.

| Combination | Seed42 /90 | Seed43 /118 |
|---|---:|---:|
| 0000 | 90 | 118 |
| 0001 | 33 | 49 |
| 0010 | 87 | 118 |
| 0011 | 42 | 47 |
| 0100 | 86 | 109 |
| 0101 | 32 | 46 |
| 0110 | 86 | 108 |
| 0111 | 34 | 42 |
| 1000 | 67 | 91 |
| 1001 | 5 | 7 |
| 1010 | 80 | 95 |
| 1011 | 19 | 12 |
| 1100 | 64 | 83 |
| 1101 | 5 | 2 |
| 1110 | 73 | 87 |
| 1111 | 0 | 0 |

At the original adjusted probabilities, changing only the quality threshold (0001) leaves33/90 and49/118 good. At the new adjusted probabilities, keeping the old threshold (1110) leaves73/90 and87/118 good. Changing raw probabilities but keeping the entire old calibration (1100) leaves64/90 and83/118 good. These are distinct estimands: new adjusted probability includes the new alpha/rule.

Seed42: saved quality calibration {'alpha': 0.9500000000000001, 'rule': 'product', 'threshold': 0.07114550341055931} → {'alpha': 0.65, 'rule': 'product', 'threshold': 0.35024737461722183}. Mean raw quality delta on this selected cohort: -0.186979.

Seed43: saved quality calibration {'alpha': 0.8, 'rule': 'product', 'threshold': 0.22114918637437264} → {'alpha': 0.75, 'rule': 'product', 'threshold': 0.5874484736243806}. Mean raw quality delta on this selected cohort: -0.226975.

All10 defect columns, in canonical order (delta is new-minus-old mean raw probability; transitions use each model’s own saved defect thresholds):

| Defect | Δp42 | 0→1 /1→0 seed42 | Δp43 | 0→1 /1→0 seed43 |
|---|---:|---:|---:|---:|
| OUTPUT:abstract | 0.007454 | 1 / 0 | 0.000383 | 0 / 0 |
| OUTPUT:artifacts | 0.013940 | 2 / 0 | 0.005907 | 0 / 0 |
| OUTPUT:intersection | -0.001610 | 7 / 0 | 0.004143 | 4 / 0 |
| OUTPUT:lowpoly | 0.117625 | 11 / 1 | 0.070816 | 12 / 0 |
| OUTPUT:noisy | 0.089108 | 7 / 4 | 0.032249 | 0 / 8 |
| OUTPUT:open | 0.006020 | 2 / 1 | 0.015330 | 2 / 4 |
| OUTPUT:partial | 0.013989 | 3 / 0 | 0.016382 | 2 / 0 |
| OUTPUT:scale | 0.001376 | 0 / 0 | 0.000426 | 0 / 0 |
| OUTPUT:set | 0.003640 | 0 / 1 | 0.011663 | 9 / 0 |
| OUTPUT:simple | -0.015544 | 1 / 2 | 0.028891 | 7 / 0 |

Quality consistency consumes all10 **raw defect probabilities**, not their thresholded binaries. Its product rule is alpha*p_quality +(1-alpha)*product(1-p_defect). Thus defect binary transitions above describe model behavior but are not direct inputs to quality consistency. Every raw probability and all four per-defect probability/threshold-source combinations are retained in the per-ID CSVs.

This is descriptive algebra, not causal attribution. Both raw quality and saved quality threshold shift substantially on the outcome-selected lost cohort. Alpha and defects interact, and binary thresholding makes their effects non-additive and order-dependent; there is no unique allocation of losses among factors. Cohort selection guarantees endpoint1111=0 and0000=all, so these counts are neither unbiased population effects nor evidence that applying another threshold would improve validation/LB. Both seeds share data and are not independent confirmations. No alternative recipe is promoted.

Primary results SHA256 `bde81cbf7f4b4387979dd0c12423dca2a4690cc85a6386cbfcefc411bef2214e`. Source/config and per-ID CSV hashes are recorded in completion_audit.json.
