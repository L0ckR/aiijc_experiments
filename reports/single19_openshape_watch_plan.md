# OpenShape dependency watcher

Prepared only; no GPU query, launcher dispatch, lease mutation or network performed during preparation/tests. Seven CPU tests passed.

Prerequisite is patch pipeline PID473879, process start20770317, exact command and provenance SHA recorded in `single19_openshape_watch_preparation.json`. Arming rejects any change to that identity or the prepared watcher/review. It waits for the actual process to terminate with owner-matching `complete`/exitcode0, verifies the patch audit prediction hash, requires a released shared lease and at least6GiB free memory. A poor patch score does not prevent OpenShape: this dependency controls resources, not model selection.

The watcher pins OpenShape review/protocol, all declared sources, package archive and members, point-cache complete manifest/full array, and pretrained weights. Small files are hashed during waiting; all inputs, including the large arrays and weights, are rehashed immediately before the single dispatch. The launcher independently verifies its package/cache, obtains the actual shared lease and checks memory again. If another job acquires the lease after the advisory probe, the launcher fails and the watcher does not retry.

Status/provenance/log use a separate fresh prefix. A durable claim and exclusive launcher log prevent automatic reuse. Interruptions or monitoring expiry leave a possibly live launcher untouched and require explicit inspection; an uncertain spawn is marked explicitly. No timeout kills a training process.

Ready command, to be run only by the root after independent watcher review:

```bash
.venv/bin/python -u scripts/single19_openshape_watch.py --arm --wait-pid 473879 --prefix reports/single19_openshape_watch473879 --deadline-seconds 43200
```

The12hour deadline covers dependency waiting and monitoring. If the prerequisite exits before arming, this plan fails closed and needs a separately reviewed terminal rearm. Existing output or launcher claim also prevents arming.
