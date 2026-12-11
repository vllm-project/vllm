# Real GPU A/B summary

Created: 2026-12-11T17:27:18.794122+00:00
Rows: 48

Real RTX 5060 + Qwen3-0.6B measurements. Offline batched generate, prefix cache reset before every case, 3 seeds per workload. Paired deltas are relative to native LRU. Small deltas within seed noise must not be presented as stable performance wins.

## shared

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 446.8902 | 8.2948% | 792.4759 | 1.9183% | 0.8424 | 0.0000% | 0.8678 | 1.3236% | 556.5129 | -0.7973% |
| arc | 3 | 398.1920 | -3.1604% | 737.8722 | -5.0379% | 0.8424 | 0.0000% | 0.8130 | -4.9986% | 590.8702 | 5.4053% |
| prefix_cost_2q | 3 | 382.9118 | -6.8936% | 727.5383 | -6.3872% | 0.8424 | 0.0000% | 0.8089 | -5.5206% | 593.7903 | 5.8812% |

## scan

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 1650.0476 | 0.0576% | 3121.8057 | 0.6359% | 0.0000 | n/a | 3.3680 | 0.3706% | 142.5234 | -0.3688% |
| arc | 3 | 1661.6000 | 0.7546% | 3112.9803 | 0.3632% | 0.0000 | n/a | 3.3618 | 0.1904% | 142.7872 | -0.1791% |
| prefix_cost_2q | 3 | 1635.6381 | -0.8326% | 3083.5679 | -0.5974% | 0.0000 | n/a | 3.3648 | 0.2739% | 142.6673 | -0.2691% |

## multi_session

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 768.2712 | -0.1756% | 1423.6285 | 1.0818% | 0.4198 | -5.9617% | 1.5673 | 0.6869% | 307.2356 | -0.6790% |
| arc | 3 | 789.9670 | 2.5423% | 1443.4803 | 2.3940% | 0.4283 | -3.8027% | 1.5849 | 1.7864% | 304.0567 | -1.7377% |
| prefix_cost_2q | 3 | 785.0294 | 1.9618% | 1437.6273 | 2.0268% | 0.4152 | -7.0219% | 1.5824 | 1.6345% | 304.4604 | -1.5976% |

## mixed

| policy | n | TTFT p50 (ms) | delta vs native | TTFT p95 (ms) | delta | cache hit rate | delta | wall (s) | delta | output tok/s | delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2q | 3 | 809.0119 | -1.1231% | 1575.8362 | 0.1111% | 0.4540 | 0.0000% | 1.6517 | 0.1903% | 290.6279 | -0.1872% |
| arc | 3 | 816.7543 | -0.1963% | 1584.4097 | 0.6516% | 0.4540 | 0.0000% | 1.6597 | 0.6736% | 289.2585 | -0.6595% |
| prefix_cost_2q | 3 | 814.5355 | -0.4517% | 1573.6814 | -0.0252% | 0.4540 | 0.0000% | 1.6435 | -0.3063% | 292.0752 | 0.3103% |
