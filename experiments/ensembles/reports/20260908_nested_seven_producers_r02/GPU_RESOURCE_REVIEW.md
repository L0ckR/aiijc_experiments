# Independent r02 resource review

All five registered resource probes passed: two successful optimizer updates each, no GradScaler skips, finite inference, and peak allocated memory below the declared8GiB ceiling. No model score was computed.

| Producer | Peak allocated GiB | Post-cold microstep seconds | Batch | Planned train+infer hours,12fits |
|---|---:|---:|---:|---:|
| SigLIP |4.835|.365/.384|4|3.52|
| DINO |4.154|.230|8|1.30|
| ConvNeXt-tiny |3.282|.093|8|1.41|
| ConvNeXt-small |5.419|.114/.123|4|2.92|
| ConvNeXt-base |7.553|.155/.194|4|4.17|

The total13.31GPU-hour projection is provisional, excludes warm-head training, source hashing, checkpoint writes, input loading and CPU contention, and is not an observed completion time. B8 has only one post-cold sample. B4 estimates use steps3/4 after first optimizer initialization; all original timings remain in GPU_RESOURCE_REVIEW.json. ConvNeXt-base has the narrowest memory margin. Actual full-fit progress should supersede this estimate without changing epoch horizons.

The original r01 source, recipes and measurements remain unchanged. Independent checkpoint replay is prepared in scripts/replay_nested_seven_gpu_producer.py; no replay GPU inference has been launched by this reviewer.
