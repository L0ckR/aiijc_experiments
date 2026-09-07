# Frozen Qwen2-VL: six separate views

Label-free extraction completed on all3074 fixed-manifest objects in 901.39 seconds; peak allocated GPU memory 4.906 GiB. Output `(3074,3,1536)` FP16, finite; IDs exactly match1553train/500cal/1021screen manifest. Original image/tile hashes, order, foreground fractions and384visualtokens/object were checked throughout.

This changes one contact sheet to six separately positioned images, retaining the original text prompt, frozen model revision and last-layer readouts. The readouts are last prompt token, mean last8text tokens and mean image tokens; they are prefill states, not generated reasoning. Causal image states do not see the later text instructions.

[Results](results.json), [card](experiment.json), [configuration](config.json), [command](command.txt). The follow-up [fixed CatBoost comparison](../../../tabular/reports/20260907_vlm_multiview_catboost_screen_r01/experiment.json) has its own card and classifier measurements. Extraction itself has no challenge score.
