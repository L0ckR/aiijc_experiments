# PointNeXt local head: six controlled fits completed

All six joint11-output classifiers completed in **217.413 s**, each with1000 actual optimizer updates. Same train1553/calibration500/screen1021, seeds42/43,40epochs, frozenDINO+SigLIP+geometry base. PointNeXt adds a learned512-D feature residual before the shared final512→11 layer. Zero disables it; mean repeats the same-stage mean; local keeps64 token vectors. Nativeglobal and XYZ are shared in mean/local.

| Seed | Zero | Mean | Local | Mean−zero | Local−zero | Local−mean |
|---|---:|---:|---:|---:|---:|---:|
|42|13.258241|13.489784|13.806950|+0.231542|+0.548708|+0.317166|
|43|13.246770|13.552035|13.551656|+0.305265|+0.304886|−0.000379|

The new point source is promising against its matched zero control. The extra benefit of keeping local variation over mean pooling is unconfirmed: conditional95%CI local−mean **[−0.003142,+0.645370] / [−0.230605,+0.225121]**. Local−zero intervals are **[+0.087354,+1.017242] / [−0.097156,+0.703967]**. These intervals condition on fitted models/recipes and reused development data; two seeds are not independent datasets.

Local−zero quality-score contribution is+0.404957/+0.257973; remaining defect contribution+0.143751/+0.046913. Mean−zero quality contribution+0.094045/+0.163008 and defect contribution+0.137497/+0.142257. Raw quality AP: zero.726773/.726696; mean.735635/.739926; local.729829/.737110. Local improves calibrated F1 but does not beat mean's raw quality AP.

For quality, local recovered/lost12/6 good objects atseed42 and1/9 atseed43; it added/corrected9/16 and3/30 false-good predictions. This does not establish that the new source solves underrepresented-good recall. Abstract/noisy have AP and F1 gains in both seeds; lowpoly/partial F1 declines. [Exact per-label contributions and transitions](data_analysis/REPORT.md).

Independent completion audit PASS: all six CPU4/B64 checkpoint replays are exact; train-only point preprocessing, source/ID/checkpoint/init/order lineage, frozen recipes/binaries, manual NumPy score/confusions and separate raw/reconciled AP were checked. Root additionally reproduced both initial states from their seeds and checked raw/frozen hashes against terminal metadata. Five targeted prefit tests passed, including exactzero train-mode outputs and base gradients. Source corrections occurred before any fit; executed sources/config stay immutable.

Decision after [adversarial review](adversarial_review/POSTFIT_REVIEW.md): preserve **all six models and their recipes**, and perform one frozen comparison on remaining5890 objects after new label-blind sampling/extraction. No seed selection, threshold refit, defect splice, new classifier fit, test submission or leaderboard score follows from this screen. The absolute level is below19 and is not directly comparable to full-refit stack7 LB14.59367.

[Primary results](output/results.json), [independent audit](independent_audit/results.json), [configuration](config.json).
