# Per-view defect MIL auxiliary: reject fixed recipe

Four CPU fits completed in65.83s, no GPU. Same single SigLIP feature classifier,
8epochs/batch64/seeds42,43, train1553/calibration500/screen1021. Main inference
unchanged. Auxiliary bag-level10defect logits use LME temperature1 and .1 loss.
Zero control executes identical allocated auxiliary branch. Three CPU tests pass;
independent source review by cpu_experiments found no blocker.

| Seed | Zero score | MIL score | Delta | Quality AP delta |
|---|---:|---:|---:|---:|
|42|13.3258751482|13.3396218170|+.0137466688|+.0037726457|
|43|13.6197483379|13.6085400326|−.0112083053|−.0013601478|

Mean delta **+.0012691818**, 1000 paired row-bootstrap95% CI
**[−.1800912468,+.1838537840]**. Quality F1 rises by+.00811524/+.01299790,
while defect F1 falls by−.00674057/−.01411873. Thus the auxiliary changes the
tradeoff without establishing an overall gain; quality ranking is also mixed.
The predetermined >=.15mean/bothpositive/bothQAPnonnegative gate is false.
Do not rescue with a temperature/coefficient sweep or promote to GPU.

Hash-verified immutable predictions/checkpoints/protocol and all-label AP:
`reports/single19_view_mil_aux/`. Recomputed calibration-only selections, four
scores/AP, exact IDs and paired CI: `reports/single19_view_mil_aux_review.json`.
This reused screen remains development evidence; the confidence interval is
conditional on fixed fitted calibration and these two seeds.
