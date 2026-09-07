# Detail-crop audit

Fixed 256-object sample (seed 2026) from the 1,021-object screen split;
1,536 individual 512x512 organizer views. Foreground is pixels with
`min(RGB) < 245`.

| Crop | Median foreground | Views with all crops >=1% foreground | Views with all crops >=5% foreground |
|---|---:|---:|---:|
| Full view | 20.27% | n/a | n/a |
| Non-overlapping 2x2 256px | 19.87% | 89.84% | 71.68% |
| Four overlapping 75% crops | 29.12% | 98.57% | 89.32% |

The selected detail crops are `(0,0,384,384)`, `(128,0,512,384)`,
`(0,128,384,512)`, `(128,128,512,512)`. They preserve much more foreground
than non-overlapping quadrants. A foreground-tight crop is deliberately not
used: it removes absolute occupancy, which carries signal for `scale`.

The cache keeps the original full-view feature and appends the maximum pooled
embedding of the four crops for each source view. Thus `scale` can still use
the global branch while localized labels can use the detail branch. This is a
label-free preprocessing decision; the crop branch is not independently
supervised with object-level defect labels.
