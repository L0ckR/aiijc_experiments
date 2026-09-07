# Actual Colab CLI verification

## Final inference result

Full inference on the existing T4 completed. The CLI lost its local session
binding after proxy authorization expired; the same runtime was recovered
using its refreshed assignment proxy and existing kernel, without allocating
a second GPU or rerunning inference.

Downloaded artifacts: `outputs/colab_submission.csv`, accompanying probability
and manifest files, and `reports/colab_inference.log`.
Comparison evidence: `reports/colab_reproduction_comparison.json`.
All 669 rows have the required plain column names, including `abstract`.
There is one changed binary label out of 7,359: `intersection` for
`0d8053f9-d6b6-4581-96fb-76614ea5859c` changes from 0 to 1.
WSL probability: 0.4398860160824375; T4: 0.4398999085356345;
threshold: 0.43988752365112305. Quality and all other labels match.
Maximum ensemble probability deviation is 0.0005367140982917018;
mean deviation is 0.000014028919109419027.

The strict replay check correctly failed rather than silently accepting this
difference. Numerical drift near the threshold is observed; the precise
hardware/kernel cause has not been isolated. No threshold was changed to
force agreement. Exact cross-environment reproduction and remote execution
of the visualization notebook remain unverified. No leaderboard result is
claimed. The chronological progress notes below describe earlier states.

After downloading the results, `colab stop -s ai-challenge-verify` confirmed
session termination to release the GPU. Unrelated CPU sessions were left
untouched. Local validation accepted the downloaded CSV; all 10 unittest
tests passed (`python -m unittest discover -s tests -q`).

Session: `ai-challenge-verify`, created specifically for this project.
Confirmed remote GPU: Tesla T4, 15360 MiB. Remote Python: 3.13.15.
Initial free disk: about 70 GB. Existing unrelated CPU sessions were not
modified or stopped.

CLI 0.6.0 was already installed and authenticated. Its installed
jupyter-kernel-client 1.0.2 failed because the CLI expects `KernelClient`.
The Google fork revision from the official CLI uv.lock was installed:

```bash
uv tool install --force --with 'jupyter-kernel-client @ git+https://github.com/googlecolab/jupyter-kernel-client.git@f18e982c3265df5e923aa9def101ab3fd737e139' google-colab-cli
```

Remote Python commands then ran successfully. The 2,082,037,760-byte
solution TAR is being uploaded in 63 pieces of at most 32 MiB, because
the CLI's upload implementation base64-encodes a whole file in memory.
Expected TAR SHA-256:
`2690c58296e98ad61b3e62313e76448c4bb7467a2d2003153f1d547b04e29aac`.

Remote background jobs launched in the persistent kernel:

- `download_job`, PID 2396: official TAR to
  `/content/ai_challenge_solution/data/AIC_data.tar`; log `/content/aic-download.log`.
- `install_job`, PID 2736: pip installation of requirements-repro.txt with
  `--no-cache-dir`; log `/content/aic-install.log`.

These are running jobs, not completed verification. Check their `.poll()`
results in the same kernel before proceeding. Do not duplicate downloads
or installation after a local observation timeout.

Remaining: assemble and hash-check `/content/aic-part-*`, extract the
bundle, finish dependency installation and dataset download/extraction,
run checkpoint inference and compare CSV, execute the visualization
notebook, download logs/results, then stop this project session. Do not
stop unrelated sessions.

## Verified setup and active inference

All 63 parts were eventually uploaded; transient connection failures for
parts 25, 39 and 50 were retried only after confirming the files were absent.
The assembled TAR matched the expected SHA-256, and all 112 bundled files
passed their individual hash checks after extraction.

Dependency installation exited 0. A fresh Python subprocess confirmed
torch 2.14.0+cu130, NumPy 2.5.2 and pandas 3.0.5, CUDA availability and a
successful CUDA tensor operation on the T4.

The known test portion occupies TAR bytes [0, 1746839040). After the download
had passed this boundary, our downloader was terminated and its available
prefix extracted. Exactly 669 PNG and 669 NPZ test files were verified.
This avoided downloading the remaining training assets for inference.
The full training data can still be downloaded separately for retraining.

Full checkpoint inference is now running remotely as kernel variable
`inference_job`, PID **5256**. Log: `/content/aic-inference.log`.
Command: Python `scripts/reproduce_final.py` from
`/content/ai_challenge_solution`. Its completion and exact CSV comparison
are not yet verified. Keep monitoring this same job; do not start a duplicate.

### Component progress

Base and runA inference completed, and the same parent job proceeded to
runB (observed child PID 7732). Base raw probabilities were downloaded to
`outputs/colab_base_probabilities.csv`: maximum absolute deviation from WSL
was .00093005, mean .00002528994. Whether those deviations affect final
binary labels remains pending the final assembled CSV comparison.
