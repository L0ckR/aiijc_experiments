# Independent bootstrap review

Content verification passes: additive READY bytes and manifest, base manifest, and embedded restorer code are pinned to the previously independently verified cache. Archives are size-checked in metadata mode and SHA-checked before local atomic publication in a full bootstrap. The restorer then verifies all restored members. Missing or corrupt metadata fails before a valid completion; an active output job.pid is rejected. Bootstrap has no upload, authentication, kernel execution or training path.

Independent checks: three existing tests passed; real local pinned addon/base manifests passed metadata validation using a clearly synthetic base-READY identity fixture; embedded restorer SHA matched. No new remote verification is implied by that fixture. No network call, 3.5GB download, large extraction or OS watcher action occurred. Fresh budget is exactly7,266,426,910bytes (archives3,532,924,680 + extracted3,599,284,502 +128MiB reserve). The conservative full budget is required even on resume, which is safe but can reject a nearly completed restore on a cramped disk.

One nonblocking resume issue was independently reproduced: an I/O/timeout exception during copyfileobj leaves its .download-* temporary file because delete=False has no finally cleanup. The previous destination remains bitwise intact, and the orphan is never accepted as complete, so corruption is not silently published. Repeated failures can nevertheless waste space. Recommended fix: try/finally unlink of the unpublished temporary path, plus an interrupted-copy test. Author notified; this review does not alter the bootstrap or claim that fix is already present.

The next VM still reads the base bytes from already-mounted Drive into its local disk; avoiding another workstation upload does not avoid that transfer. Dedicated /content/single19_* paths, separate stage/output, the1800-second deadline and fresh source provenance remain required for execution.

## Resolved follow-up

The author added try/finally cleanup of unpublished copy temporaries. Independent rerun now passes4tests, including injected TimeoutError, old-destination preservation and no orphan temporary. The earlier reproduced orphan issue is resolved in bootstrap SHA8f4befd207919f8131b0d26fbb01da8b559737b4d0c756ae2c8422a20c40145a. No remote cache or OS watcher changed.
