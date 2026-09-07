# Second independent lease spawn review: pass

Real SIGTERM delivered to a separate CPU-only owner process in three controlled windows; a real dummy child inherited the lease fd through pass_fds. Only temporary directories and our own dummy processes were used. No GPU, live lease mutation, watcher change or rearm.

| Signal point | Metadata after owner exits | Competitor result |
|---|---|---|
| After begin_spawn, before Popen | orphaned_spawn; no child | StaleLease, no automatic acquisition |
| After successful Popen, before track_child | orphaned_spawn; child not recorded | Five acquisition attempts denied while child alive; StaleLease after child exit |
| After track_child | orphaned_child; PID/starttime recorded | Five acquisition attempts denied while child alive; StaleLease after child exit |

The owner process exited after its signal handler unwound the context. The dummy child remained independently alive until the test instructed it to exit through a private file. This independently verifies that close-only release preserves the inherited flock open-file description; explicit LOCK_UN is not performed in an uncertain spawning window or while the tracked child is alive.

Source review: begin_spawn sets self.spawning before metadata writing, so handled interruption during that write remains conservative. Failed Popen also leaves orphaned_spawn and requires manual inspection, even with no child. track_child captures PID plus /proc starttime; a child exiting before capture fails closed. Normal child_finished occurs only after wait and rejects a still-live matching identity. The pipeline calls begin_spawn immediately before Popen, passes lease.fd explicitly, then tracks the child. Source hashes below match the spawn-fix preparation record and remained unchanged during this review.

- src/single19_gpu_lease.py: e4c5b2e4d04a6bf26eacb16c48d93857785c74710a10645ccb6ab66a86daacbf
- scripts/single19_patch_pool_pipeline.py: cf620a23018b612572d263d2b73566376610bf3ee26cf2e673bfe731824cd192

Rearm semantics are deliberately fail-closed: child exit releases the OS lock, but does not silently clear orphan metadata. For orphaned_spawn the metadata may lack a child PID, so checking only owner death is insufficient. Any manual recovery must first establish no surviving actual workload/descriptor holder, archive the previous provenance, and prepare fresh source fingerprints/claim handling. Do not unlink a live lease inode or overwrite metadata merely to permit another acquisition. This review performed no recovery.

This is an advisory protocol among cooperating launchers. It does not stop unrelated GPU programs, and assumes the actual workload retains the inherited fd. Descendants retaining it can conservatively prolong exclusion beyond the immediate child's exit. Those limits do not invalidate the reproduced handled-SIGTERM fix.

Independent three-process-window audit PASS; all seven existing lease tests PASS. Machine evidence: single19_lease_second_audit.json and single19_lease_second_tests.log. Reproducer: scripts/single19_lease_second_audit.py.
