# VLM SFT on independent defect questions

The fixed two-seed screen completed. This is our Qwen2-VL-2B LoRA transfer of the text-SFT idea; it is not an exact reproduction of [VLM³](https://github.com/facebookresearch/VLM3), whose paper uses Qwen3-VL-4B and large 3D-task datasets. The local input contains six normal-map views on one organizer contact sheet.

| Arm | Score | Quality F1 | Weighted defect F1 | Quality AP |
|---|---:|---:|---:|---:|
| base | 6.694428 | 0.339888 | 0.329555 | 0.243734 |
| seed42 | 9.644945 | 0.455796 | 0.508699 | 0.399972 |
| seed43 | 9.564143 | 0.449612 | 0.506802 | 0.419828 |

SFT improves over the matched untrained QA control, but both9.64/9.56 scores are far below the stronger trained image classifiers. This does not establish a useful standalone candidate. [The fixed complementarity check](../../../ensembles/reports/20260907_vlm_sft_expert_complementarity_r01/README.md) also finds effectively zero semantic-four benefit and a negative all-defect result for seed43. No submission was exported from this recipe.

## Fixed protocol

- Manifest:1553 train /500 calibration /1021 reused development-screen objects. Two seeds42/43; one full pass per seed,195 updates with batch8; learning rate1e-4. No held-out model selection, early stopping or HPO.
- Qwen2-VL-2B revision895c3a49bc3fa70a340399125c650a463535e71c; LoRA rank8/alpha16 on q/k/v/o of all28 language-attention layers:2,179,072 trainable parameters. Original language weights and vision encoder frozen.
- One shared image-and-definitions prefix with384 visual tokens;11 independent question branches. Attention exposes prefix and the branch itself, with branch position reset. No true label enters any branch input.
- Full-vocabulary next-token CE supervises11 binary responses, with no formatting-token loss. Inference uses conditional p(1) from vocabulary tokens0/1; each threshold is fit only on calibration500. No quality blend.
- Frozen-base adapter-off control uses the identical questions and inference. Models are independently reinitialized to the same base plus fresh adapter per seed.
- Total 2138.20s (35.64min), CUDA peak 6,088,826,368bytes. Saved adapters and prediction files have provenance hashes.

## Validation and limits

Eight deterministic CPU tests passed: LoRA freeze/restoration, exact sparse CE and gradients, independent packing and branch isolation. Real-Qwen FP32 packed/unpacked preflight passed1e-3 tolerance; BF16 outputs are not asserted identical across different tensor layouts. [Independent CPU audit](INDEPENDENT_AUDIT.md) checks exact IDs/labels and score replay. [Runtime versions](runtime.json) and the isolated dependency overlay are recorded; the existing project environment is required.

The first seed has no quality probabilities above0.5, but calibration recovers moderate ranking. This is not a metric bug or evidence that threshold adjustment can close the gap to the strong baseline. Absolute F1/AP and the matched strong-model complementarity check control that conclusion.

The previous frozen-Qwen feature-head scores are a different readout and are not the matched control here. Likewise, one pass over1553 labeled objects with a frozen visual encoder does not reproduce VLM³ training at its original scale. Six explicit images are only [CPU input-contract tested](../20260907_vlm_multiview_input_probe_r01/README.md); their task performance remains unmeasured.

[Results](results.json), [configuration](config.json), [command](command.txt), [card](experiment.json), [adapter hashes](adapter_manifest.json). To reproduce, use a fresh output/model directory in a copied config; the runner rejects an existing results.json.
