# Paired continuation of the KD SigLIP student

Four fixed fits use outer0 and seeds42/43: three additional epochs of the head alone versus the same continuation with blocks23–26 and final norm trainable. The attention pool stays frozen. Each arm starts at its original KD40 head and uses the same saved geometry, teacher, new sample order and GPU head computation.

The frozen control gets a fresh encoder cache. Before fitting, one discarded training update compares cached and live head execution. All final predictions come from loaded checkpoints; the producer checks reload on16 development rows and does not claim a full double replay. All four raw endpoints precede calibration, and all recipes precede held evaluation.

This is a development comparison, not a new leaderboard result. The old CPU KD40 endpoint is a reference; the primary contrast is last4 minus head continuation. See config.json and command.txt for exact execution.
