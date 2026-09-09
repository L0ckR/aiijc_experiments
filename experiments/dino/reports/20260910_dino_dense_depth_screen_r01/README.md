# Dense DINO depth controlled screen

Prepared, no metrics. Four fixed fits: depth4/depth12 × seeds42/43. Common train-only40epoch head per seed, fixed3 final epochs. Sample-weighted tail, exact585 optimizer updates, zero skipped required. Raw held scores cannot select epochs.

All blocks use eval forward mode as production; trainability alone changes. Patch embedding and positional/CLS parameters remain frozen. Saved external weights plus trainable delta replay all1521 cal/screen rows. Saved calibration is v2 fit only500cal. Reused screen and seeds are not independent validation datasets. Resource suggests few-minute arm compute; disk/image decoding and replay add overhead.

CPU tests: two passed via runpy; g766 recomputed from train1553 only.
