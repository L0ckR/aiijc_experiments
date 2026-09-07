# Supervised nonlinear bottleneck before CatBoost

A fixed 30-epoch metric-weighted MLP learns a 64-dimensional representation from joint frozen SigLIP SO400M and DINOv2-L descriptors. Its hidden features are concatenated with the same selected geometry and passed to the same CatBoost as an equal-width PCA64 control. The bottleneck, scalers and CatBoost use only 1,553 train rows; 500 calibration rows select quality consistency and thresholds; 1,021 screen rows are scored once.

PCA64 scored **12.909271** (`quality_f1=0.652941`, weighted defect F1 `0.637986`). The nonlinear bottleneck scored **13.109431** (`quality_f1=0.666667`, weighted defect F1 `0.644276`), delta **+0.200159**. It therefore answers the bounded question positively: supervised nonlinear compression is better than matched PCA for this CatBoost pipeline.

It still trails the earlier no-reduction SigLIP CatBoost score **13.274512** under the related fixed-screen protocol. Because the split is reused development data and only one seed/configuration was tested, this result does not justify full refit or an LB submission. The next justified ablation is label-specific bottlenecks or residual features that retain raw embeddings, with a raw-input matched control.
