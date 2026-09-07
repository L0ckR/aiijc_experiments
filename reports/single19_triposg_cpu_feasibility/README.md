# TripoSG CPU feasibility

**GO for deterministic raw surface preprocessing; NO-GO for model/GPU execution.** 32 raw meshes generated exact repeatable 204800×6 inputs and official 8192 pre-FPS candidates. Native `torch_cluster.fps` is unavailable and the upstream import is commented, so exact 2048 query-token compatibility remains blocked. No checkpoint, GPU, Colab, or training was used.
