# First-update diagnostic: completed

Two fresh seed42 replicas each performed one optimizer update on the same first8 training objects, without calibration/held targets. Execution11308 returned0. Initial-model SHA, all four input/RNG/logit records and losses match exactly. Of76 gradient tensor hashes,45 differ; post-update model hashes differ too. Largest absolute norm difference from historical metadata2.86102294921875e-6 (relative3.497821295e-6). Sampled parameter name and max update1.049041748046875e-5 match exactly.

Observed backward/optimizer results are not bitwise reproducible under this recipe; the responsible operation was not isolated. Two replicas of one seed do not give a universal noise bound. The continuation guard rtol1e-5/atol1e-6 applies only to four initial scalar norms. No score or completed classifier was produced. See [primary results](output/results.json).
