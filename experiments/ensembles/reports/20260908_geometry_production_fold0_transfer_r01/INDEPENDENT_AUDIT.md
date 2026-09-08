# Independent audit

Saved binaries replay the reported metric exactly. Historical baseline, coupled stat10, and the actual separate-quality stat10 reference replay exactly; every unchanged output block is bit-exact.

| Primary comparison | Total delta vs zero | Quality contribution | Defect contribution | Conditional 95% CI |
|---|---:|---:|---:|---:|
| geom2 quality 10% − zero quality 10% | +0.042776 | +0.042776 | +0.000000 | [-0.001895, +0.100577] |
| geom2 defects 10% − zero defects 10% | +0.003066 | +0.000000 | +0.003066 | [-0.021485, +0.026037] |

Against the v2 production baseline, geom2 quality is +0.014122 and geom2 defects is -0.025574. The matched-zero primary contrasts are +0.042776 for quality and +0.003066 for defects; both conditional intervals include zero. This is reused fold0 development evidence and does not establish production or leaderboard gain.
