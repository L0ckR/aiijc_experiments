# Resource-only transform prefetch

PASS: same16 objects, each104 unchanged GPU batches /596 views. All four AB/BA passes exactly reproduced every descriptor value and dtype against the sequential reference and saved original resource (explicit slot_valid bool→uint8 schema conversion only). No labels, fits, thresholds, or queued pipeline changes.

| Pass | Mode | Wall seconds | Read task seconds | Transform task seconds | GPU transfer+forward seconds |
|---|---|---:|---:|---:|---:|
| 1 | sequential | 8.9602 | 0.8986 | 3.3932 | 4.2820 |
| 2 | prefetch4 | 6.9270 | 1.0937 | 3.7090 | 5.8677 |
| 3 | prefetch4 | 4.5938 | 1.1432 | 3.2401 | 3.7339 |
| 4 | sequential | 7.3562 | 0.7522 | 2.0291 | 4.2146 |

Sequential mean 8.1582s; prefetch mean 5.7604s: observed wall reduction 29.39% (1.416× speed). Both paired rounds favor prefetch. Peak CUDA allocated446228480 bytes (0.416GiB); cumulative process peak RSS2206.18MiB versus1661.02MiB after first sequential pass. This is shared-process RSS, not an isolated allocation comparison. Thread task times overlap and must not be added to infer elapsed time. GPU phase includes transfers and synchronization.

External GPU contention and CPU/cache warmness vary: AB/BA mitigates but does not eliminate these effects. Only16 fixed resource objects were measured; no full3074 throughput promise. The previous30s resource included additional organizer/repeat encodings, whereas this test matches the596-view full-extractor workload. Safe integration would require a new versioned encoder and registration; current queued source/config remain unchanged.

Source SHA256 `ff93c4fcb9e0eb4ba1fee1515180595ecceefd8690c10b7b293f32e55d2172ba`; config `7d4603a7d411a5b4267f8b9f6eaa2004f0ac0fee3c554d6558fb06fd2eed3675`; primary results `69f4c4695954182533c6ad52e692bd54186a2d4ca603484d02139e062749a844`. Launch PID1180654 and UTC timestamp recorded in launch.json.
