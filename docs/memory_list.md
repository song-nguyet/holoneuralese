# Episodic memory listing and stats

Date: 2027-01-01. Source: `src/holoneuralese/episodic_memory.py`,
`cli.py`, `mcp_server.py`.

## API

- `EpisodicMemoryStore.list_episodes(session_id=None, limit=50, offset=0)`
  returns metadata rows ordered by episode id:
  `{episode_id, session_id, topic, stored_branches, created_at}` (no
  `ntp_uri`, roles map, or vectors). Optional `session_id` filters; `limit`
  must be an int in `[1, 200]`, `offset` an int in `[0, 1_000_000]`.
  Malformed `roles_json` rows are skipped like recall/export.
- `EpisodicMemoryStore.stats()` returns `dim`, `episodes`, `sessions`,
  `earliest_created_at`, `latest_created_at` (timestamps None when empty).
- CLI: `memory-list --db ... [--session-id ...] [--limit N] [--offset N]`
  and `memory-stats --db ...`.
- MCP: `holo_memory_list` with optional `session_id`, `limit` (1-200),
  `offset` (0-1,000,000); invalid args return JSON-RPC `-32602`.
  `holo_memory_stats` takes an empty arguments object and returns
  `EpisodicMemoryStore.stats()`; unknown/extra args return `-32602`.
  Total MCP tools now 21.

## Notes and caveats

Listing is local SQLite metadata access only and does not decode capsules or
compute semantic rankings; use `memory-recall` for semantic retrieval and
`memory-export` for full records. Results depend on stored valid rows; corrupt
role JSON rows are omitted. No new benchmark is needed (metadata listing, not
a numerical method); tests cover store methods, session filter, pagination
bounds/validation, CLI and MCP outputs/tool count in
`tests/test_memory_list.py`.
