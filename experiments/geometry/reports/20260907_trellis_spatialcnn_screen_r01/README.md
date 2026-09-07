# Raw TRELLIS spatial CNN screen

Raw 8 × 16³ posterior latents use train-only channel normalization and a two-layer 3D CNN, then a 128-dimensional embedding joins geometry in FrozenViewHead. Matched zero-input controls have identical initialization. Fixed 8 epochs, seeds 42/43; train 1553, calibration 500, reused screen 1021.

| Seed | Zero | Raw spatial CNN | Delta |
|---|---:|---:|---:|
|42|13.275403|12.956666|-0.318737|
|43|13.438797|12.810248|-0.628549|

Mean score delta -0.473643; quality AP deltas [-0.10180411181454041, -0.12188397833420983]. This recipe is rejected. Training completed in 10.51 seconds on RTX 4070 Ti SUPER.

| Label | AP delta 42 | AP delta 43 |
|---|---:|---:|
|OUTPUT:abstract|-0.020617|+0.007727|
|OUTPUT:artifacts|-0.010615|+0.024723|
|OUTPUT:intersection|-0.003445|+0.060003|
|OUTPUT:lowpoly|-0.010124|-0.059509|
|OUTPUT:noisy|-0.009042|-0.012360|
|OUTPUT:open|+0.028588|-0.016788|
|OUTPUT:partial|+0.019445|-0.016073|
|OUTPUT:scale|-0.014471|+0.014154|
|OUTPUT:set|-0.015248|+0.023890|
|OUTPUT:simple|+0.004229|-0.007502|
|OUTPUT:quality|-0.101804|-0.121884|
