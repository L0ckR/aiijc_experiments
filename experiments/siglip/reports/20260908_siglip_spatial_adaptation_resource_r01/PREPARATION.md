CPU2 targeted tests PASS: frozen/trainable same forward with different backbone gradient; all-white spatial input finite. Strict actual SigLIP checkpoint CPU load PASS. Dataset/GPU not executed. Resource16 required before full. Full budget estimate awaits smoke. All cache and source hashes pinned. This is joint spatial/global fine-tuning, distinct from earlier pooled-only adaptation and frozen dense heads.
Existing relevant regression tests additionally pass: five single19_dense tests and four visual_lora tests. Runner CLI --help passed.

Validation commands (all passed before GPU):

- `.venv/bin/python -m unittest discover -s tests -p test_spatial_visual_lora.py` (2)
- `.venv/bin/python -m unittest discover -s tests -p test_single19_dense.py` (5)
- `.venv/bin/python -m unittest discover -s tests -p test_visual_lora.py` (4)
- `.venv/bin/python scripts/spatial_siglip_adaptation_controlled.py --help`

Actual resource strict pretrained load and finite backward/forward passed in `results.json`, source and config hashes preserved.
