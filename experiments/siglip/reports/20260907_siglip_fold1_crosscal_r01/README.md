# SigLIP metric fine-tune fold-1 cross-calibration

Epoch-1 OOF probabilities from the same 4-block metric fine-tune protocol were compared with the existing fold-1 BCE head on identical 2965 IDs. Common three-part fit-only calibration gives baseline 14.182089 and candidate 14.244937, delta +0.062848. The direction is positive but much smaller than fold2, so this is evidence of an unstable fold-dependent gain, not a promotion or an LB estimate.
