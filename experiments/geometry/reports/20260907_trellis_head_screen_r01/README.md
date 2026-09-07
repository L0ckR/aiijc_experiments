# TRELLIS pooled geometry head screen

Fixed8epochs CPU matched FrozenViewHead with geometry concatenated to536 TRELLIS descriptors, versus536 zeros. Train1553/calibration500/screen1021; seeds42/43. Train-only feature normalization. Calibration-only thresholds/rule. Historicalscreen has been reused.

| Seed | Zero score | TRELLIS score | Delta |
|---|---:|---:|---:|
|42|13.448786|13.437369|-0.011418|
|43|13.466400|13.155781|-0.310619|

Mean delta **-0.161018**. QualityAP deltas[-0.02518882890738694, -0.03091559866465121]. No promotion or submission. This rejects this pooled concatenation recipe, not all uses of raw3D latents.

| Label | AP delta seed42 | AP delta seed43 |
|---|---:|---:|
|OUTPUT:abstract|+0.006653|-0.005325|
|OUTPUT:artifacts|+0.016990|-0.002868|
|OUTPUT:intersection|+0.000842|-0.001178|
|OUTPUT:lowpoly|-0.013400|-0.020422|
|OUTPUT:noisy|-0.003605|+0.001020|
|OUTPUT:open|+0.028193|-0.001865|
|OUTPUT:partial|-0.035754|-0.059596|
|OUTPUT:scale|+0.032522|+0.004285|
|OUTPUT:set|-0.006816|+0.011081|
|OUTPUT:simple|+0.017414|+0.008231|
|OUTPUT:quality|-0.025189|-0.030916|

Pretrained TRELLIS spatial latent8×16³ remains in data/trellis_latent_screen_r01. The512 pooledspatial descriptors plus24channelstats may discard fine detail;64³ input itself loses subvoxel structure. Rawlatent learnedspatial processing was not tested here.
