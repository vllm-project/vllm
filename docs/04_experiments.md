# 04 · CPU Trace 实验：阶段性成果

状态：**阶段性成果（已实测）**。以下是本项目自己的合成 trace 与块级模拟器结果，
**不是**真实 vLLM/RTX 5060 的 TTFT 或吞吐提升。所有数字来自
`benchmarks/kv_cache_eviction/results/cpu_trace_final.csv`。

## 1. 实验配置（可复现）

```
cd ~/vllm-opt/vllm-kv-cache
source ~/.venvs/vllm-kv-cache/bin/activate
python -m pytest tests/kv_cache_opt -q --confcutdir=tests/kv_cache_opt
python benchmarks/kv_cache_eviction/run_simulation.py \
  --capacity 32 --n-requests 300 --seeds 1 2 3 --max-active 4 \
  --tag cpu_trace_final
python benchmarks/kv_cache_eviction/summarize.py
```

- 环境：WSL2 Ubuntu 22.04 / Python 3.12.16 / pytest 9.2.0，**未安装 torch/vLLM**。
- 固定：容量 32 blocks、300 requests/run、最大并发 4、block token cost 16–24。
- 策略：`native_lru`（原生语义）、`lru`、`2q`、`arc`、`prefix_cost_2q`。
- 工作负载：`shared`（长共享 System Prompt）、`scan`（突发一次性长 Prompt）、
  `multi_session`（6 会话、热点偏斜）、`mixed`（共享→扫描→共享阶段切换）。
- 每个 workload × policy × seed 为一次独立运行，共 60 行原始 CSV。

## 2. 结果（3 seed 均值）

| workload | policy | block hit | token hit | recomputed tokens |
| --- | --- | ---: | ---: | ---: |
| shared | native_lru | 0.6621 | 0.7455 | 19600 |
| shared | prefix_cost_2q | 0.6621 | 0.7455 | 19600 |
| scan | native_lru | 0.1653 | 0.2285 | 40192 |
| scan | 2q / arc / lru | 0.1653 | 0.2285 | 40192 |
| scan | prefix_cost_2q | 0.1660 | 0.2294 | 40144 |
| multi_session | native_lru | 0.3755 | 0.4122 | 28980 |
| multi_session | 2q | 0.3763 | 0.4132 | 28933 |
| multi_session | arc | 0.3691 | 0.4052 | 29327 |
| multi_session | prefix_cost_2q | **0.3917** | **0.4301** | **28100** |
| mixed | native_lru | 0.4779 | 0.5775 | 24336 |
| mixed | prefix_cost_2q | 0.4797 | 0.5796 | 24216 |

### PrefixCostAware-2Q 相对原生 LRU 的均值变化

| workload | block hit | token hit | recomputed tokens |
| --- | ---: | ---: | ---: |
| shared | +0.00% | +0.00% | 0.00% |
| scan | +0.40% | +0.40% | −0.12% |
| multi_session | **+4.33%** | **+4.33%** | **−3.04%** |
| mixed | +0.36% | +0.36% | −0.49% |

## 3. 解释与边界（必须随结果一起引用）

1. `shared` 负载中共享前缀完全放得下，所有策略等价 —— 这是**预期结果**，
   不能拿来宣称策略优势。
2. `scan` 单个 seed 结构相同（只有 unique tag 随 seed 变化），3 个 seed 的结果几乎一致；
   这里的 +0.40% 只能算**微弱指示**，不足以证明 scan-resistant 收益。
3. `multi_session` 是唯一稳定获益的负载（3 个 seed 的 block hit 分别为
   0.381/0.391/0.403，基线 0.362/0.379/0.385）。收益来源是热点会话前缀被
   probationary admission 与链位置权重保护；这是**模拟环境中的算法结果**。
4. `arc` 在 multi_session 上**劣于**原生 LRU（0.3691 vs 0.3755）。
   如实报告：策略并非全面占优。
5. CPU 事件开销（模拟器内 `perf_counter` 计时，含计时器本身成本）：
   原生 LRU hit/free/victim 约 0.10–0.19 µs，PC2Q 约 0.75–1.33 µs。
   即策略元数据维护有明显额外开销；真实 GPU 的端到端 A/B 见 `06_gpu_experiments.md`，
   其中未观察到稳定的 TTFT / 吞吐收益，且受限 multi_session 命中率反而下降。
6. 因此当前可以写的结论是：
   “在块级 CPU 模拟器的多会话偏斜负载下，自研策略使重计算 token 下降约 3%（3 seed 均值）”；
   **不能**写成“vLLM 推理性能提升 3%”或“TTFT 降低 3%”。

## 4. 数据完整性

- 全部 60 行运行都通过 `SimPool.validate()`：free queue 与策略候选集合一致、
  无重复/负数 ref_cnt、ghost history 与 lazy heap 有界。
- 单元测试：64 项全部通过（策略语义、并发命中、双释放顺序、随机操作序列、
  ARC ghost、PC2Q 链价值与 cost 权重、模拟器生命周期）。
- 原始 CSV/JSON 已保存在 `benchmarks/kv_cache_eviction/results/`；
  不提交大文件，结果集当前规模很小（<100 KB）。
