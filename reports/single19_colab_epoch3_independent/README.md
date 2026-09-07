Final cloud run completed three epochs; saved best remains epoch2, byte-identical to the immutable epoch2 OOF. Cross-calibrated score 14.288226760; quality AP 0.797237453.

Against epoch1: delta −0.050872523, paired95% CI [−0.266588855,+0.162703741]; AP declines from 0.800245477. Against epoch2: delta0, CI[0,0], identical AP and probabilities. No new best or evidence for promotion.

Actual last epoch3 same-row score is 14.413060959. The producer did not save separate last-epoch probabilities, so its crosscal/AP cannot be claimed from final best OOF. Calibration/evaluation are separated within the reused development fold; checkpoint selection is not independent validation. All snapshot file hashes and read-only modes independently checked.
