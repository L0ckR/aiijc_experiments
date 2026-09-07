# Independent OpenShape watcher review: PASS

Reviewed exact watcher SHA e12d5c73b5bfce22af35f8f97d657d349c95c594c53c8ca44205aa9f43c9d23a and preparation SHA0fa2fab970e25648a9457db793023949c9a86b4796f0cfda486e53f7ee92db00. Current prerequisite identity PID473879/starttime20770317, exact command and immutable preparation/provenance hashes match. Independently checked81 combined source/package/cache/weight pins plus the preparation digest. No source edits, arm, GPU query or GPU use.

Seven watcher tests and seven shared-lease tests pass. Negative coverage includes PID reuse, changed preparation command/provenance, wrong status owner, missing/failed/nonzero terminal completion, changed source bytes, busy/orphaned lease, failed spawn and duplicate dispatch. The shared-lease suite includes the actual handled-SIGTERM window between inherited-FD Popen and child tracking.

Dependency launch requires the captured process to be terminal, its same-owner status complete/exit0, its final prediction checksum matching the produced audit, unchanged pinned provenance/source, released lease and free-memory probe. The actual launcher reacquires the lease atomically and rechecks memory, so losing the advisory probe race results in one failed attempt rather than overlapping starts. Launcher uses begin_spawn before inherited-FD Popen and preserves the child-held lock on interrupted tracking. Watcher itself owns no GPU lease to release accidentally.

Exclusive watcher claim, exclusive launcher log and downstream launcher claim provide durable one-shot guards. A signal after launcher spawn can leave the independently protected child running; watcher records ambiguity where possible and never retries or kills it. This is intentional fail-closed recovery behavior, not a promise that interruption stops training. Pinning the prerequisite provenance after its last planned update is appropriate at current training stage; any unexpected rewrite aborts.

JSON evidence: reports/single19_openshape_watch_research_review.json. Test logs: reports/single19_openshape_watch_research_review_tests.log and reports/single19_openshape_watch_research_lease_tests.log.
