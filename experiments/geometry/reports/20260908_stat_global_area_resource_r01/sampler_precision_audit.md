# Sampler precision audit

Nonlocal features are bit-exact on all 16 resource meshes. Local values on `tri_sampled=0` meshes are only numerically close because the two algebraically equivalent point expressions associate floating operations differently; the maximum observed absolute difference was `2.565644541263623e-08` and 20 values changed after float32 casting. The downstream matched head will reuse legacy local values on every `tri_sampled=0` row, so the global branch differs only on legacy face-capped rows.
