# Colab lifecycle audit

Two server-confirmed allocation losses occurred. This audit only read local source and existing history; it made no allocation, authentication, kernel or VM calls.

| Session | Created (UTC) | Last logged successful operation | First keepalive404 | Local prune after server check |
|---|---|---|---|---|
| single19-aug |13:24:58|14:06:59 execution|14:08:30|14:09:00|
| single19-reuse |14:13:11|14:31:57 download|14:34:27|14:36:47|

Both keepalive daemons started successfully. The replacement daemon recorded a second404 at14:35:27 and only then stopped with `consecutive_4xx_errors`. No early daemon exit is observed. No `user_requested` termination event appears, and no shutdown/unassign call was found in logged code. CLI runtime cleanup closes channels with kernel ownership disabled; it does not ordinarily delete the allocation.

The404 response is generic Google HTML and carries no quota/scope/policy explanation. These records do not establish why the platform removed the allocations. Successful pings are not logged; their server acceptance cannot be independently reconstructed. A transient earlier network failure is insufficient to explain either loss.

Before another long allocation: obtain any actual backend/UI disconnect explanation, retain bounded transport/SDK handling, and use finite work units with frequent external checkpointing. The Contents monitor uses direct HTTP GET with finite timeouts; a busy kernel cannot inherently block it. A third identical multi-hour job without intermediate checkpoints would repeat the same exposure. Increasing keepalive traffic is not an evidence-based remedy.

Detailed sanitized evidence: `reports/single19_colab_lifecycle_audit.json`.
