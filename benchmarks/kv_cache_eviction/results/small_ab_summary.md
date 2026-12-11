# Real GPU A/B summary

Created: 2026-12-11T17:21:44.723281+00:00
Rows: 48

Real RTX 5060 + Qwen3-0.6B measurements. Offline batched generate, prefix cache reset before every case, 3 seeds per workload. Paired deltas are relative to native LRU. Small deltas within seed noise must not be presented as stable performance wins.

## shared

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 404.0984 | 6.7101% | 752.1741 | 4.3009% | 0.8424 | 0.0000% | 0.8301 | 3.0940% | 578.3734 | -2.9889% |
| arc | 3 | 412.5706 | 8.8581% | 778.1352 | 7.8668% | 0.8424 | 0.0000% | 0.8565 | 6.3268% | 561.6843 | -5.8234% |
| prefix_cost_2q | 3 | 381.6143 | 0.7186% | 735.0776 | 1.9367% | 0.8424 | 0.0000% | 0.8156 | 1.3179% | 588.5984 | -1.2404% |

## scan

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 1641.9436 | 2.7073% | 3108.4290 | 2.5065% | 0.0000 | n/a | 3.3725 | 2.0796% | 142.3304 | -2.0292% |
| arc | 3 | 1647.1062 | 3.0454% | 3106.8935 | 2.4582% | 0.0000 | n/a | 3.3487 | 1.3554% | 143.3409 | -1.3357% |
| prefix_cost_2q | 3 | 1654.0073 | 3.4672% | 3118.0061 | 2.8242% | 0.0000 | n/a | 3.3642 | 1.8284% | 142.6815 | -1.7878% |

## multi_session

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 778.3245 | 1.7952% | 1430.6877 | 1.2731% | 0.4198 | -5.9617% | 1.5805 | 0.8957% | 304.7202 | -0.8753% |
| arc | 3 | 767.8713 | 0.5098% | 1420.0666 | 0.6159% | 0.4283 | -3.8027% | 1.5619 | -0.2387% | 307.9824 | 0.2401% |
| prefix_cost_2q | 3 | 762.7671 | -0.3109% | 1418.3320 | 0.3233% | 0.4152 | -7.0219% | 1.5642 | -0.1812% | 308.2002 | 0.2256% |

## mixed

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 798.8342 | -0.8753% | 1546.7081 | -1.4834% | 0.4540 | 0.0000% | 1.6206 | -1.5198% | 296.2067 | 1.5526% |
| arc | 3 | 806.6175 | 0.0901% | 1564.5881 | -0.3451% | 0.4540 | 0.0000% | 1.6396 | -0.3688% | 292.7658 | 0.3736% |
| prefix_cost_2q | 3 | 799.7243 | -0.7566% | 1558.5361 | -0.7301% | 0.4540 | 0.0000% | 1.6363 | -0.5642% | 293.3414 | 0.5712% |
