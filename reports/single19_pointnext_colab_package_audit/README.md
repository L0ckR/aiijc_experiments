# PointNeXt archive versus current plan audit

**NO-GO to dispatch.** The archive hash and package manifest agree with the recorded inert preparation, and its runtime contains strict 96-key loading plus native `torch_cluster`/`torch_scatter` equivalence gates. It has not run those gates.

Two fail-closed gaps prevent it from satisfying the current candidate plan. `gate.py` advances on AP for intersection/lowpoly/open only (`ap[[2,3,5]]`), while the plan requires a positive mean AP change across **open/intersection/noisy/lowpoly**; `noisy` is omitted. It also checks `nvidia-smi` idleness and memory but does not acquire/validate the required shared `reports/single19_gpu_start.lease` or record a priority after current work.

Do not stage, bootstrap, or modify this archive. A replacement package must pin its own manifest, retain all existing runtime checks, add fail-closed lease acquisition/identity validation, encode the four-label AP advancement predicate including noisy, and state its priority. It must then receive an independent audit before any dispatch.
