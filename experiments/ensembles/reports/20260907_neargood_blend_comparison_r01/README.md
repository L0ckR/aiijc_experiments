# Near-good fold-2 fixed-blend comparison

The user-reported near-good single-SigLIP LB 14.253156 is +.309427 over the
previous full-SigLIP single LB 13.943729, but those submissions have different
training and calibration protocols and cannot establish causality. This report
instead compares matching fold-2 OOF rows inside the fixed nonlearned blend.

Both arms use defects=.45 SigLIP+.45 DINO+.1 stat and quality=.5 SigLIP+.5
DINO. On the same 2,996 fold-2 IDs with three complementary calibration/held
partitions, near-good scores 14.518141 versus old SigLIP 14.341237 (+.176904).
Quality F1 rises .725183→.737945 and weighted defect F1 .708941→.713869.

The three held deltas are +.245807, −.024571 and +.305548; the conditional
paired bootstrap95 is [−.009618, .391610]. Because one partition is negative
and the interval includes zero, no test blend was created. Old queue SigLIP
uses epoch2 on fold2 whereas near-good uses epoch1, so the experiment measures
the complete source replacement rather than near-good weighting alone.
