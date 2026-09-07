# Clean Colab inference and visualization verification

Fresh T4 session `ai-challenge-fp32-final` executed the original packaged
`notebooks/colab_reproduce.ipynb` without editing its cells. The solution archive
was transferred in 63 chunks and its SHA256 verified before notebook execution:
`692432504cc371d8c3998ddad5bf210adb8b5c8d5a7ff089ac50ac263b2ce98b`.

The notebook verified all 151 package hashes, installed pinned dependencies,
downloaded and extracted the official 669 PNG / 669 NPZ test split, ran all
nine neural checkpoints and geometry inference, blended predictions, validated
the CSV and asserted byte equality against the packaged FP32 reference. It then
executed the visualization notebook, including its schema, threshold, reference
and manifest assertions.

Downloaded and locally verified evidence:

- `notebooks/colab_reproduce_verified.ipynb`: all 5 code cells executed, no error
  outputs; SHA256 `e5f8eae96090a99bce16915ebf509db3dff6c9d1600b52f305babc0b6c7b1004`.
- `notebooks/visualization_colab_executed.ipynb`: all 9 code cells executed, no
  error outputs; SHA256 `80ba6320bac710cd630c290971db36594a81070dfc88b0b6a4d4b7b48a4bc0a6`.
- `outputs/colab_final_submission.csv`: byte-identical to the packaged reference,
  SHA256 `c2927f42c3c22cd5ccbb8505be84cd2396cc31ea3461b08afde8a285ffd9b122`.
- `reports/colab_full_notebook.log`: full remote execution log.

The CLI's direct notebook download serializes a Python dictionary rather than
JSON; original notebook bytes were retrieved inside a TAR to avoid this client
bug. No notebook cells or model predictions were changed by this workaround.

This verifies the complete inference/visualization bootstrap, not a full training
run or leaderboard performance. The requested 15.64576 and rank 1 remain
unverified. The training notebook and final model training recipe still need a
separate reproducibility audit; inference success alone cannot prove training.
