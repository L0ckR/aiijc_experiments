# Independent live protocol review

No fatal lineage, target-staging, optimizer, or split issue was found in the pinned source/config. The run fits on 5,461 IDs only; calibration 500 and original-fold-0 held 3,003 are disjoint and cover all 8,964 canonical IDs. The warm head, geometry scaler, class weights, and partial-backbone updates use only training labels. All four raw artifacts and checkpoint reload attestations are persisted before calibration labels; all recipes and binaries are persisted before held labels.

The update calculation is internally consistent: 5,461 rows at microbatch 2 gives 2,731 microsteps and 683 optimizer updates per epoch, hence 2,049 across three fixed epochs. Accumulation weights handle the final partial window. Both depths share seed, order, warm head, precision policy, optimizer family, and epoch budget. The first successful update requires finite positive gradients for every trainable block and a nonzero earliest-block parameter update.

The eventual audit must distinguish producer GPU replay (`max_abs <= 1e-6` plus exact binaries) from independent metric recomputation. It must not read held labels until `raw_complete.json`, `calibration_complete.json`, and terminal `results.json` all exist and attest completion. Original fold 0 has prior project history and is development evidence rather than pristine validation.
