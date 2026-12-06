# Embeddings scripts (ported from `jsboige/Embeddings`)

Execution and monitoring scripts of the fleet embeddings service
(`https://embeddings.myia.io`, `qwen3-4b-awq-embedding`, 2560 dims). They moved here
on 2026-12-06 (user decision Q-P2026-1, see
[`docs/embeddings-code-migration-plan.md`](../../docs/embeddings-code-migration-plan.md)).
Benchmarks and the Qdrant round-trip test are in `scripts/testing/embeddings/`.

| File | Role |
|---|---|
| `embeddings-utils.ps1` | dot-sourced helpers: config, colours, API calls, GPU stats |
| `embeddings-service.ps1` | `start`, `stop`, `status`, `logs`, `restart` |
| `embeddings-monitor.ps1` | `snapshot`, `watch`, `log`, `qdrant` |
| `embeddings-test.ps1` | `health`, `embedding`, `batch`, `stress` |
| `embedding-batching-proxy.py` | batching relay in front of vLLM; no container mounts it on po-2026 (compose read 2026-12-06) |

## Running them from the fork

The scripts do not look in their own folder any more: `.env`, the compose file and
`logs\` live in the **execution folder**, given by `EMBEDDINGS_ROOT`.

```powershell
$env:EMBEDDINGS_ROOT = 'C:\Production\Embeddings'   # po-2026 (D:\Production\Embeddings on po-2023)
pwsh -NoProfile -File myia_vllm\scripts\embeddings\embeddings-service.ps1 status
```

Without `EMBEDDINGS_ROOT` the root is `myia_vllm\scripts`, where none of these exist:
the scripts then run on their defaults, with an empty Qdrant key.

## What differs from the execution repo

- `QdrantApiKey` has an empty default here. The execution repo carries a literal in
  `scripts/embeddings-utils.ps1` (and in two archived scripts and a setup note); that
  value is dead (401 on both routes, measured 2026-12-06) and must not come back.
  `QDRANT_API_KEY` in `.env` is the only source.
- The hardcoded `..` paths read `$SCRIPT:ExecRoot` instead: `.env` in utils, the
  compose file in service (three places), `logs` in monitor.

## Known traps

- `embeddings-service.ps1` calls `docker-compose`, the v1 command name. With only the
  Compose v2 plugin installed, run `docker compose -f <EMBEDDINGS_ROOT>\docker-compose.qwen3-4b-awq.yml` instead.
- `embeddings-utils.ps1` defines `Write-Error` and `Write-Warning`: once it is
  dot-sourced, they shadow the cmdlets.
- The scripts address `localhost` (port 8004, Qdrant 6333): run them on the seat that
  serves.
