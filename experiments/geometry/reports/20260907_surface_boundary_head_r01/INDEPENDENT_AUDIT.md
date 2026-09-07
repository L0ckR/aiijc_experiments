# Independent post-run audit

**PASS.** Saved probabilities and binaries replay all four competition scores, every per-label F1/AP and the score-contribution sums exactly. Both arms use identical initial weights within each seed, identical IDs/labels and one SigLIP cache. The 40-column scaler exactly replays from train1553 only. All pinned source hashes and both 1,000-draw paired intervals remain unchanged.

| Seed | zero40 | surface40 | Delta | Conditional 95% CI | Quality AP delta |
|---:|---:|---:|---:|---:|---:|
| 42 | 13.370027 | 13.478020 | +0.107992 | [-0.082700, 0.318646] | +0.007730 |
| 43 | 13.526447 | 13.533825 | +0.007378 | [-0.218041, 0.252333] | +0.003754 |

Both point estimates and quality AP move upward, but the second score delta is nearly zero and both intervals cross zero widely. This is weak directional evidence that boundary/orientation features contain some complementary signal, not stable validation of a gain. Screen1021 is reused development data and calibration selected different epochs between zero and surface arms.
