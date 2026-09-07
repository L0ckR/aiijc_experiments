# Independent audit

PASS. Baseline replay: 14.389712622910. Selected `paqa_q10`; submitted and exploratory candidate CSVs are byte-identical to the preserved r01 outputs.

- `baseline`: Δ +0.000000000; partitions +0.000000000/+0.000000000/+0.000000000; CI [+0.000000000, +0.000000000]; eligible=False.
- `surface_def10`: Δ -0.038292913; partitions -0.065169737/-0.021632445/-0.042286448; CI [-0.077134635, -0.001481233]; eligible=False.
- `surface_q10`: Δ -0.052523981; partitions +0.016010339/-0.127624442/-0.036178011; CI [-0.144143916, +0.032344232]; eligible=False.
- `paqa_q10`: Δ +0.030770962; partitions +0.062305296/-0.000503651/+0.016933823; CI [-0.104471173, +0.165695613]; eligible=True.
- `surface_both10`: Δ -0.090816895; partitions -0.049159398/-0.149256887/-0.078464459; CI [-0.189026180, -0.002769180]; eligible=False.
- `surface_def10_paqa_q10`: Δ -0.007521951; partitions -0.002864441/-0.022136097/-0.025352625; CI [-0.145409051, +0.131489372]; eligible=False.
- `zerohead_def10`: Δ -0.034311204; partitions -0.067504682/-0.016822126/-0.030346885; CI [-0.068813808, -0.000500856]; eligible=False.
- `nested`: Δ +0.019743337; partitions +0.062305296/+0.000000000/+0.000000000; CI [-0.014218001, +0.058711293]; eligible=False.

All recomputed metrics, contribution sums, intervals, eligibility, nested split contracts, and CSV contracts match. The selected PAQA quality-only submission changes 4 cells in 4 objects, all in `quality`; all ten defects remain exact.

Threshold diagnostic: 418 thresholds across 38 saved recipes; zero at .001/.999, zero exact ties, zero half-float32-ULP risks (minimum distance/half-ULP 7.32). Therefore clipping and float32 midpoint storage caused no prediction changes in this run. The synthetic boundary bug remains real outside these observed calibrations.

This is reused-development evidence. PAQA quality-only has a positive point estimate but its conditional interval crosses zero; it is a reviewable exploratory CSV, not a proven LB improvement.
