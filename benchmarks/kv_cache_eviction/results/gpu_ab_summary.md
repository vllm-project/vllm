# Real GPU A/B summary

Created: 2026-12-12T03:40:26.974618+00:00
Rows: 48

Real RTX 5060 + Qwen3-0.6B measurements. Offline batched generate, prefix cache reset before every case, 3 seeds per workload. Paired deltas are relative to native LRU. Small deltas within seed noise must not be presented as stable performance wins.

## shared

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 77.2719 | 3.6454% | 106.1757 | -1.6674% | 0.8424 | 0.0000% | 0.2074 | -2.9997% | 2316.1820 | 3.3104% |
| arc | 3 | 82.5234 | 8.7910% | 106.1273 | -1.5314% | 0.8424 | 0.0000% | 0.1982 | -7.3796% | 2423.1283 | 7.9866% |
| prefix_cost_2q | 3 | 78.0393 | 1.2783% | 99.6793 | -7.6016% | 0.8424 | 0.0000% | 0.2005 | -6.2231% | 2397.8033 | 6.9879% |

## scan

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 681.3314 | 0.0621% | 1235.7685 | 5.1509% | 0.0000 | n/a | 1.3588 | 3.4320% | 353.3527 | -3.2980% |
| arc | 3 | 698.4210 | 2.2975% | 1167.9494 | -0.5957% | 0.0000 | n/a | 1.2904 | -1.7681% | 372.0617 | 1.8342% |
| prefix_cost_2q | 3 | 661.9014 | -2.4960% | 1160.4507 | -1.2155% | 0.0000 | n/a | 1.2832 | -2.3024% | 374.1162 | 2.4052% |

## multi_session

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 99.8685 | 1.5502% | 132.5514 | 0.4468% | 0.7607 | 0.0000% | 0.2249 | 1.0273% | 2135.7780 | -0.9592% |
| arc | 3 | 99.7866 | 1.2453% | 120.0735 | -9.0410% | 0.7607 | 0.0000% | 0.2129 | -4.3744% | 2256.2353 | 4.6004% |
| prefix_cost_2q | 3 | 92.4946 | -7.5141% | 120.2319 | -8.8741% | 0.7607 | 0.0000% | 0.2134 | -4.1310% | 2250.2489 | 4.3341% |

## mixed

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 353.2660 | 2.1276% | 448.0369 | 1.2237% | 0.4660 | 0.0000% | 0.5507 | 0.7161% | 871.6469 | -0.7042% |
| arc | 3 | 306.3582 | -11.5269% | 448.5967 | 1.3492% | 0.4660 | 0.0000% | 0.5480 | 0.2217% | 875.9349 | -0.2180% |
| prefix_cost_2q | 3 | 390.9956 | 12.1737% | 441.5548 | -0.2388% | 0.4660 | 0.0000% | 0.5410 | -1.0664% | 887.3850 | 1.0821% |
