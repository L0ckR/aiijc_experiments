# PointNeXt native GPU resource: completed

The fixed 16 training objects completed in **56.483 s**, including imports and preprocessing. All single-object repeat arrays were exactly equal. Comparing the first two objects alone versus together produced maximum absolute difference **9.536743e-6**, within the fixed 1e-4 batch tolerance. The extraction recipe will use batch1. No target table was opened, and no classifier or challenge score was measured.

Each object yields **64 × 1024** final-stage local descriptors, matching64 XYZ positions and masks, plus a **1024** native global descriptor. Earlier stages were1024×64,512×128,256×256,128×512. Memory peak including warmup: **0.154394 GiB allocated / 0.220703 GiB reserved**. The process used the isolated Python3.10/Torch2.1cu118 runtime, FP32, TF32 disabled; strict96-key checkpoint load. Large-DINO training continued on the same GPU.

The forthcoming locality contrast retains the same native global descriptor in both arms; local tokens are compared with the repeated arithmetic mean of the same final encoder stage. XYZ, masks and projections remain equal. This avoids confounding locality with the extra pretrained global-SA transformation. No architecture or training recipe for that classifier has been executed yet.

Before first execution the independent critic's objections were resolved: nonempty-output refusal; external300s timeout; the dense65-neighbor test requires exactly32 returned neighbors and saves their indices; total peak includes warmup. CPU and GPU tiny FPS returned[0,3,1]; native neighbor selections are saved separately and are not asserted universally equivalent across devices. Original source/config were repinned before the first resource run.

Primary results: [output/results.json](output/results.json). Source, config, all16NPZ hashes and row-input hashes are recorded; root independently rechecked available config/input/artifact hashes after terminal exit0. The runtime's Torch version is older than converter metadata asks for; this successful bounded forward does not imply every library API is supported. No training-data-scale or leaderboard benefit follows from this resource result.
