# Real GPU A/B summary

Created: 2026-12-12T03:40:27.006136+00:00
Rows: 96

Real RTX 5060 + Qwen3-0.6B measurements. Offline batched generate, prefix cache reset before every case, 3 seeds per workload. Paired deltas are relative to native LRU. Small deltas within seed noise must not be presented as stable performance wins.

## shared

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 6 | 360.5190 | 1.3763% | 689.9419 | -0.6502% | 0.8424 | 0.0000% | 0.7643 | -0.9726% | 628.0821 | 1.0294% |
| arc | 6 | 368.4508 | 3.6127% | 700.1309 | 0.8177% | 0.8424 | 0.0000% | 0.7721 | 0.0508% | 621.9731 | 0.0592% |
| prefix_cost_2q | 6 | 364.4757 | 2.3607% | 695.3786 | 0.1078% | 0.8424 | 0.0000% | 0.7667 | -0.6657% | 626.1843 | 0.7214% |

## scan

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 6 | 1577.9382 | -0.4048% | 2982.1950 | -0.3078% | 0.0000 | n/a | 3.2127 | -0.3030% | 149.4145 | 0.3099% |
| arc | 6 | 1583.1752 | -0.0720% | 3007.7842 | 0.5446% | 0.0000 | n/a | 3.2384 | 0.4904% | 148.2358 | -0.4841% |
| prefix_cost_2q | 6 | 1587.8250 | 0.2226% | 2994.8754 | 0.1180% | 0.0000 | n/a | 3.2224 | 0.0002% | 148.9596 | 0.0054% |

## multi_session

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 6 | 726.7594 | -0.7066% | 1343.4360 | -0.9015% | 0.4501 | 1.0677% | 1.4834 | -1.3069% | 324.3588 | 1.3264% |
| arc | 6 | 745.7455 | 1.9113% | 1368.8792 | 0.9810% | 0.4485 | 0.7018% | 1.5055 | 0.1566% | 319.6585 | -0.1518% |
| prefix_cost_2q | 6 | 755.4893 | 3.2208% | 1392.5771 | 2.7137% | 0.4500 | 1.0602% | 1.5298 | 1.7694% | 314.7036 | -1.7050% |

## mixed

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 6 | 772.9443 | -1.4628% | 1502.4891 | -0.8437% | 0.4540 | 0.0000% | 1.5720 | -0.6605% | 305.3887 | 0.6972% |
| arc | 6 | 782.3471 | -0.2623% | 1516.5970 | 0.0850% | 0.4540 | 0.0000% | 1.5844 | 0.1210% | 302.9655 | -0.1054% |
| prefix_cost_2q | 6 | 783.4297 | -0.1240% | 1525.7397 | 0.6887% | 0.4540 | 0.0000% | 1.5956 | 0.8294% | 300.9131 | -0.7817% |
