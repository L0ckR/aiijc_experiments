# Existing-runtime native Colab UI plan

Prepared 2026-09-06 after authoritative server confirmation that single19-alt no longer exists. No fourth allocation or browser navigation performed by this audit.

## Supported connection path

Installed CLI implementation: `/home/lockr/.local/share/uv/tools/google-colab-cli/lib/python3.13/site-packages/colab_cli/commands/utility.py`, function `url` (lines 34–126).

After root allocates and confirms a new runtime:

1. Run `colab url -s <exact-new-session>` with a short outer deadline. This only reads existing local session state; it does not allocate or authenticate.
2. Open the exact returned official Colab URL in a separate tab using `mcp__codex_app__open_in_codex` browser target, or CLI `--open` if an appropriate authenticated system browser is available.
3. URL carries both `?dbu=<encoded /tun/m/endpoint>` and `#datalabBackendUrl=https://colab.research.google.com/tun/m/endpoint`. Source comments state this skips `/tun/m/assign` and attaches the existing VM. It does not embed an access token or runtime proxy token.
4. Confirm the UI actually shows the intended existing backend; merely opening the URL is insufficient proof. If authentication is required, user handles it. Do not click generic Connect if it would allocate another backend.
5. Begin useful GPU smoke/training promptly and stream genuine training progress. No synthetic activity, auto-click keepalive, quota workaround, or guarantee of runtime retention.

## Available UI capabilities and limitation

The computer-use SKILL.md plus guidance and confirmations were read. Deferred `mcp__node_repl__js` exists, but initialization fails before running JavaScript: `sandboxCwd is not a local file URI: file:///home/lockr/projects`. No Windows app inspection or input occurred. No authentication dialog automation is permitted by the skill.

`mcp__codex_app__open_in_codex` can open a URL in the current task browser panel, but no callable browser inspection tool was found in the current tool catalog. Therefore a successful open call alone cannot establish authenticated Colab attachment.

## Interpretation of the third runtime loss

Root's authoritative server query reports no active sessions (`reports/single19_colab_alt_sessions_check.log`). Earlier Contents API 404s included a known installed marker and could not establish a prefetch stage. The third runtime disappeared before GPU training started. GPU idleness during provisioning is a possible hypothesis, not a demonstrated cause. Native UI attachment is a bounded diagnostic change, not a proven fix or resource-retention guarantee.
