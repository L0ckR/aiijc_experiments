# Independent export audit

PASS. Both 669-row CSVs were reconstructed from their original OOF/test probability columns and the recorded fold2 calibration recipe. Calibration IDs are exactly all 2,996 fold2 IDs; test IDs are 669 unique IDs in template order. Column order is exactly `abstract, artifacts, intersection, lowpoly, noisy, open, partial, scale, set, simple, quality`. All recorded source hashes remain unchanged.

The quality source is exactly `.5 near-good SigLIP + .5 DINO` over all 11 channels. The defect source is exactly `.45 near-good SigLIP + .45 DINO + .10 stat` over ten channels. Independently refitting the registered block recipe reproduces alpha `.1`, rule `product`, quality threshold `.3035994470`, and all ten defect thresholds exactly. Manual application reproduces every submitted cell.

- `submission_neargood_separate.csv`, SHA `d72dfdd96cceb02fdbfc01f691d86139eb5685c9e57bd3873192a27cd1398826`: 174 changed cells across 139 objects versus best; 35 quality and 139 defect changes. Its ten defect columns exactly equal the earlier coupled near-good export.
- `submission_neargood_quality_only.csv`, SHA `7b520fde4f78200cb3ec325fbef50f91842bc25f8f77664d386792dd57402703`: 35 changed quality cells across 35 objects; all ten defect columns exactly equal the best stat10 submission.

This verifies construction and lineage only. Test labels are unavailable, neither file has an LB result, and the positive local fold2 comparison mixes old SigLIP epoch2 with near-good epoch1. No leaderboard gain is claimed or inferred.
