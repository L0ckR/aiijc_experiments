# Single-model CPU supervised-compression probe

One fixed SigLIP descriptor cache, selected geometry; independent PLS2 and PCA models, each with one eleven-output ridge head. Every representation/scaler/head fitted on training rows only. Components (16/32/64), ridge alpha (.1/1/10/100), thresholds and quality consistency selected using calibration only; screen evaluated once after selection. Score uses w1=w2=10.

PLS2: **12.982978** (quality F1 .660194, artefacts F1 .638104), chosen 16 components/alpha .1. PCA control: **12.968844**, chosen 64 components/alpha .1. Delta **+.014134**, paired bootstrap 95% [-0.520127998667422, 0.5544384264198746]. Neither reaches the historical neural head baseline or target19; no full-fold promotion. This is a reused development screen, not independent validation.

Two synthetic tests verify changed held-out features/labels cannot change fitted projections and reject invalid fit sizes. Command: `.venv/bin/python scripts/single19_cpu_test_pls.py`.
