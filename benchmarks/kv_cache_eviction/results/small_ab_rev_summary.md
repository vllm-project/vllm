# Real GPU A/B summary

Created: 2026-12-12T03:40:27.033901+00:00
Rows: 48

Real RTX 5060 + Qwen3-0.6B measurements. Offline batched generate, prefix cache reset before every case, 3 seeds per workload. Paired deltas are relative to native LRU. Small deltas within seed noise must not be presented as stable performance wins.

## shared

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 358.7101 | 0.9101% | 686.1428 | -1.1997% | 0.8424 | 0.0000% | 0.7612 | -1.3880% | 630.7412 | 1.4532% |
| arc | 3 | 361.4213 | 1.6459% | 685.9005 | -1.2444% | 0.8424 | 0.0000% | 0.7571 | -1.9112% | 634.0451 | 1.9929% |
| prefix_cost_2q | 3 | 365.8111 | 2.8057% | 694.7811 | 0.0520% | 0.8424 | 0.0000% | 0.7613 | -1.3567% | 630.5425 | 1.4329% |

## scan

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 1580.3244 | -0.2584% | 2994.7387 | 0.1096% | 0.0000 | n/a | 3.2292 | 0.2070% | 148.6504 | -0.2046% |
| arc | 3 | 1578.1911 | -0.3901% | 3009.2506 | 0.5909% | 0.0000 | n/a | 3.2399 | 0.5345% | 148.1788 | -0.5249% |
| prefix_cost_2q | 3 | 1594.1001 | 0.6210% | 3000.3800 | 0.3031% | 0.0000 | n/a | 3.2260 | 0.1127% | 148.7958 | -0.1035% |

## multi_session

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 727.3164 | -0.6579% | 1348.2985 | -0.5612% | 0.4501 | 1.0677% | 1.4887 | -0.9644% | 323.2615 | 0.9744% |
| arc | 3 | 741.4738 | 1.3401% | 1357.3982 | 0.1650% | 0.4485 | 0.7018% | 1.4973 | -0.3748% | 321.2993 | 0.3778% |
| prefix_cost_2q | 3 | 762.6033 | 4.2226% | 1412.2103 | 4.2247% | 0.4500 | 1.0602% | 1.5530 | 3.3553% | 309.6637 | -3.2374% |

## mixed

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 786.0643 | 0.2200% | 1518.1367 | 0.1943% | 0.4540 | 0.0000% | 1.5858 | 0.2160% | 302.7254 | -0.1773% |
| arc | 3 | 784.5552 | 0.0115% | 1519.2599 | 0.2593% | 0.4540 | 0.0000% | 1.5838 | 0.0807% | 303.0821 | -0.0669% |
| prefix_cost_2q | 3 | 800.1941 | 2.0170% | 1552.3005 | 2.4434% | 0.4540 | 0.0000% | 1.6227 | 2.5418% | 295.8104 | -2.4627% |
