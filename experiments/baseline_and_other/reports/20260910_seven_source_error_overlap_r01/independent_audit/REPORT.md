# Independent audit

**PASS.** The 8,964 IDs and labels match the nested evaluation artifact and canonical `train.csv`; the saved stack7 binaries replay the reported score `14.252818100693684`. All 21 outer/source lineage chains verify: each producer fit only its outer `dev_ids`, predicted exactly `cal_ids + held_ids`, and its saved prediction hash matches its fit report. Each source's block-v2 recipe is tied to that outer calibration-ID hash, and independently applying it to outer-held raw probabilities reproduces every saved source vote. Thus outer-held labels do not enter producer fitting or calibration.

For quality, stack7 makes 801 errors. Exactly 163 have all seven calibrated source decisions wrong; 638 have at least one correct source decision. The complete histogram by number of correct sources is `[163,182,186,119,111,32,7,1]`. These counts and the saved per-label decomposition replay exactly.

The truth-selected repair also replays exactly at `18.369964636398393`, but this is an oracle upper-bound diagnostic. It uses each held label to decide whether to replace a stack error and is neither a model metric nor an achievable gain. Source disagreement alone does not provide a deployable selector, and unanimous threshold errors can still retain information in continuous probabilities.
