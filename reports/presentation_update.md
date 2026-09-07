# Presentation verification

Rebuilt `presentation.pdf` using `scripts/build_presentation.py` after the
validation failure gallery and actual T4 comparison became available.
It contains 17 slides. Added slides 14–17 cover labeled validation errors,
the actual numerical Colab discrepancy, and the unsuccessful threshold
regularization experiment. Slides 8–9 were updated to distinguish completed
local notebook execution from unverified full clean-Colab execution.

Pages 14–17 were rasterized with pdftoppm and visually reviewed: headings,
body text, gallery captions and images fit the page. Scores are taken from
saved reports; leaderboard achievement is not claimed. EfficientNet's
single-fold result is explicitly provisional while the remaining folds run.

The existing distribution TAR predates this presentation update. Rebuild
the final archive after experiment selection to include the latest PDF;
do not describe the older TAR as containing this 17-slide revision.
