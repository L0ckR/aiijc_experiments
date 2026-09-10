# Wording correction, source/result bytes retained

The first limitations entry in the executed analysis source and results incorrectly says that calibration IDs differ. They do not: both runs use exactly the same500 calibration IDs in the same order. Root verification independently confirmed this, the same3003 held IDs, and historical1553 train as a subset of5461. Changed factors are training data, optimizer updates585→2049 and fitted preprocessing. The score comparison remains unchanged.

The contribution-sum check occurs after target extraction because it requires labels. ID/partition and prediction coverage checks precede extraction; the original report sentence suggesting all metric checks happened before labels has been corrected.

See root_verification.json for exact binary-recipe and independent NumPy metric replay. Original analysis.py and results.json bytes remain unchanged.
