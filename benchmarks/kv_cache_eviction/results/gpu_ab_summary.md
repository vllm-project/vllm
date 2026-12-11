# Real GPU A/B summary

Created: 2026-12-11T17:12:42.474761+00:00
Rows: 48

Real RTX 5060 + Qwen3-0.6B measurements. Offline batched generate, prefix cache reset before every case, 3 seeds per workload. Paired deltas are relative to native LRU. Small deltas within seed noise must not be presented as stable performance wins.

## shared

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 80.2682 | -23.8841% | 103.1893 | -28.8923% | 0.8424 | 0.0000% | 0.2110 | -16.1904% | 2276.4088 | 38.0063% |
| arc | 3 | 119.1226 | -20.3644% | 148.4438 | -17.7376% | 0.8424 | 0.0000% | 0.2509 | -7.1222% | 1995.1514 | 11.7763% |
| prefix_cost_2q | 3 | 83.0974 | -26.6398% | 107.3776 | -28.0544% | 0.8424 | 0.0000% | 0.1990 | -20.5592% | 2412.4647 | 47.3023% |

## scan

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 681.0508 | -3.5360% | 1211.0372 | 0.0757% | 0.0000 | n/a | 1.3556 | -0.9726% | 354.1972 | 0.9884% |
| arc | 3 | 704.5875 | -0.2126% | 1213.5361 | 0.2692% | 0.0000 | n/a | 1.3621 | -0.4949% | 352.4899 | 0.5043% |
| prefix_cost_2q | 3 | 684.9642 | -2.8964% | 1215.1531 | 0.3876% | 0.0000 | n/a | 1.3483 | -1.5033% | 356.1045 | 1.5377% |

## multi_session

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 117.2658 | 22.3361% | 135.3788 | -3.6083% | 0.7607 | 0.0000% | 0.2287 | -0.4145% | 2099.9435 | 0.4265% |
| arc | 3 | 110.9719 | 16.5738% | 138.3648 | -1.2229% | 0.7607 | 0.0000% | 0.2334 | 1.6451% | 2057.1843 | -1.6065% |
| prefix_cost_2q | 3 | 110.2503 | 15.9135% | 137.6894 | -1.6737% | 0.7607 | 0.0000% | 0.2327 | 1.3084% | 2064.2407 | -1.2825% |

## mixed

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 394.6429 | 16.8759% | 467.9299 | -0.1519% | 0.4660 | 0.0000% | 0.5789 | 0.4517% | 829.4305 | -0.4430% |
| arc | 3 | 364.2316 | 8.1265% | 476.2557 | 1.6157% | 0.4660 | 0.0000% | 0.5806 | 0.7338% | 827.0272 | -0.7274% |
| prefix_cost_2q | 3 | 355.9671 | 8.4140% | 464.3397 | -0.9048% | 0.4660 | 0.0000% | 0.5731 | -0.5473% | 837.7617 | 0.5659% |
