# 3D-PAQA frozen feature CPU screen — prepared

This preregistered downstream screen consumes an aligned cache with `item_id[3074]`, `embedding[3074,512]`, and six ordered 3D-PAQA scores. It never loads meshes or the upstream model.

The fixed manifest supplies train1553, calibration500, and reused screen1021. Three deterministic heads are fitted on train only: logistic regression on six scores, logistic regression on 512+6 features, and CatBoost on six scores. Standardization for LR is fitted on train1553 only. Each head is evaluated standalone, then mixed at fixed `.90 SigLIP + .10 PAQA` for quality-only and defect-only block-isolated arms for both saved SigLIP seeds. All calibration recipes use calibration500 only. Screen labels are read only for final metrics, AP, decomposition, confusion counts, and a 1000-draw paired conditional bootstrap without refitting.

The cache hash must replace the placeholder before central preregistration. The exact selected SigLIP scores must replay or execution fails. Screen1021 has extensive prior reuse, so results are comparative screening evidence rather than independent validation.

The HF dataset card exposes Objaverse source metadata, but exhaustive membership comparison requires downloading its full metadata and mapping Objaverse asset IDs. Challenge UUIDs alone cannot establish absence of overlap. No overlap claim is made.
