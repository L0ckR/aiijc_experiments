# Six-image VLM input probe

CPU contract passed for all eight first training IDs in 1.798 seconds. No labels, model, embeddings, GPU, or task score were used.

| Input | Original dimensions | Processor dimensions | Image grids | Visual tokens/object | Prefix length |
|---|---|---|---|---:|---:|
| One contact sheet | [(1536, 1024)] | 672 × 448 | one [1,32,48] | 384 | 598 |
| Six explicit images | six [(512, 512)] | each 224 × 224 | six [1,16,16] | 384 | 608 |

All crops match the exact original 3-column × 2-row organizer layout in row-major order, using `src.data.split_six_views`; no per-view framing or foreground crop changes were applied. Crop RGB hashes and source RGB hashes are recorded for all eight examples. All IDs are present. Batch tensors remain CPU and have no padding. The two processors use identical tokenizer and definitions; image limits are 200704–301056 pixels for the sheet and exactly50176 pixels per separate image.

The difference is explicit image segmentation and ten extra image boundary tokens, while the visual token budget stays fixed. This is not a claim that preprocessing pixels, image positions, embeddings, or predictions are equivalent. The previous frozen Qwen semantic feature extraction used one contact sheet; the checked local VLM scripts did not use six separate images.

Reusable helper: `scripts/vlm_multiview_inputs.py::multiview_batch(processor, sheets, definitions, add_generation_prompt=False)`. Supply a processor configured with min_pixels=max_pixels=50176. It returns CPU processor inputs, the shared prompt text, and flattened sample-major/row-major tiles.

Training quality remains untested. A future matched comparison must keep labels, train/calibration/screen split, token budget, LoRA recipe and random seeds fixed while varying only single-sheet versus six-image input handling. The current running packed-SFT runner was not modified.
