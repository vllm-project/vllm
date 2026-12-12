# 06 · 真实 GPU 实验：设计、结果与结论

状态：**已完成（2026-12-12，ghost 标识修复后重跑）**。本文只记录真实运行过的结果；
模拟结果见 `04_experiments.md`。修复前的 144 行数据已归档到
`results/archive_pre_ghost_fix/`，**不可引用**。

## 1. 实验平台

| 项目 | 实测值 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Laptop 8GB |
| 模型 | `/home/jhb/huggingface/Qwen3-0.6B`（本地完整权重） |
| Python / venv | 3.12.16，`/home/jhb/vllm-opt/.venv` |
| vLLM | `0.35.0+precompiled`，源码 worktree 基线 `4cc0dd4` |
| PyTorch / Triton | `2.14.0+cu132` / `3.8.0` |
| FlashInfer / Transformers | `0.7.6.post1` / `5.25.1` |
| 策略选择 | `VLLM_KV_EVICTION_POLICY` 或 `run_vllm_bench.py --policy` |
| 关键导入 | `PYTHONPATH=/home/jhb/vllm-opt/vllm-kv-cache`，确保加载修改后的 worktree |

TTFT 从 `RequestOutput.metrics.first_token_latency` 读取。该字段只有在引擎启用统计
（`LLM(..., disable_log_stats=False)`）时才会挂载；否则 `metrics is None`。
缓存命中率按 `sum(num_cached_tokens) / sum(len(prompt_token_ids))` 计算。

## 2. 实验设计

每个策略单独启动一个引擎，避免运行中切换策略；每个 case 前调用
`llm.reset_prefix_cache()`，使前缀缓存、策略候选与 ghost 状态归零。

| 参数 | 取值 |
| --- | --- |
| workload | `shared`、`scan`、`multi_session`、`mixed` |
| seed | 1、2、3 |
| 请求数 | 60 / case |
| 生成参数 | `max_tokens=8`，`temperature=0`，seed 随 case 固定 |
| 指标 | TTFT p50/p95、cache hit rate、wall time、output tok/s |
| 全容量 | 自动 KV 预算，日志报告 320 blocks / 20,480 tokens |
| 受限容量 | `kv_cache_memory_bytes=67,108,864`（64 MiB），576 tokens / 36 blocks |
| 顺序控制 | 受限实验跑两轮：正序 `native→2q→arc→pc2q` 与逆序 `pc2q→arc→2q→native` |

逆序轮的目的：区分“策略真实效果”与“先启动引擎较冷、后启动引擎较热”的启动顺序偏差。

## 3. 已完成运行

| 运行 | tag 前缀 | 规模 | 证据文件 |
| --- | --- | --- | --- |
| 全容量 A/B | `gpu_ab` | 4 policy × 4 workload × 3 seed = 48 行 | `vllm_gpu_ab_*.csv`、`gpu_ab_summary.md/json` |
| 受限容量 A/B（正序） | `small_ab` | 48 行 | `vllm_small_ab_*.csv`、`small_ab_summary.md/json` |
| 受限容量 A/B（逆序） | `small_ab_rev` | 48 行 | `vllm_small_ab_rev_*.csv`、`small_ab_rev_summary.md/json` |

共 144 行 CSV，全部为 ghost 逻辑标识修复后的最终代码产出；原始 stdout/stderr 日志
保存为对应 `results/<tag>.log`。修复前那轮 144 行数据不再使用。

## 4. 结果

### 4.1 全容量：无缓存压力，策略基本不生效

自动 KV 预算下缓存容量足够大，四种策略在四类 workload 上的 cache hit rate **完全一致**：

| workload | native / 2q / ARC / PC2Q cache hit rate |
| --- | ---: |
| shared | 0.8424 |
| scan | 0.0000 |
| multi_session | 0.7607 |
| mixed | 0.4660 |

因此该轮里 TTFT / wall 的百分比变化不能归因于淘汰策略：同一轮中
`multi_session` 的 PC2Q TTFT p50 是 −7.51%，`mixed` 的 PC2Q 却是 +12.17%，
而 `mixed` 的 ARC 是 −11.53% —— 命中率完全相同却出现十几个百分点的正负摆动，
只能解释为批处理调度与启动顺序噪声。**不写成性能提升。**

### 4.2 受限容量：修复 ghost 标识后，命中率差异转为小幅正向且完全可复现

在 64 MiB / 576 tokens 下，`multi_session` 出现真实缓存压力。正序与逆序两轮中，
每个策略、每个 seed 的 `cached_tokens` **逐位相同**，说明命中率是确定性的，
不是启动顺序造成的：

| policy | 正序命中率 | 逆序命中率 | 相对 native |
| --- | ---: | ---: | ---: |
| native | 0.4455 | 0.4455 | — |
| 2q | 0.4501 | 0.4501 | **+1.03%** |
| arc | 0.4485 | 0.4485 | **+0.67%** |
| prefix_cost_2q | 0.4500 | 0.4500 | **+1.01%** |

`shared`（0.8424）与 `mixed`（0.4540）三策略与 native 完全相同；`scan` 全为 0
（一次性 Prompt 无可复用前缀，这是设计使然）。

### 4.3 修复前后对照：ghost 标识 bug 是上一轮“−7%”的主因

| policy | 修复前（5e072b0） | 修复后（当前代码） |
| --- | ---: | ---: |
| 2q | 0.4198（−5.96%） | 0.4501（+1.03%） |
| arc | 0.4283（−3.80%） | 0.4485（+0.67%） |
| prefix_cost_2q | 0.4152（−7.02%） | 0.4500（+1.01%） |

也就是说：ghost 队列按 `block_id` 索引时，槽位复用会把无关内容误判成 ghost hit，
把没有复用价值的内容提前塞进 protected 层，反而挤掉了真正的热点前缀；修复后
这一层保护才真正起作用。收益幅度很小（相对 +1%），但在两个方向、三个 seed 上完全一致。

### 4.4 时间指标：仍不能声称 TTFT / 吞吐收益

受限 `multi_session` 的 TTFT p50（ms，3 seed 均值）：

| 轮次 | native | 2q | arc | pc2q |
| --- | ---: | ---: | ---: | ---: |
| 正序 | 742.2 | 726.2（−2.2%） | 750.0（+1.1%） | 748.4（+0.8%） |
| 逆序 | 732.0 | 727.3（−0.6%） | 741.5（+1.3%） | 762.6（+4.2%） |

PC2Q 在命中率略高的同时，TTFT 两轮都略差；2Q 两轮都略好，但幅度只有 0.6–2.2%，
且在 `mixed` 上符号翻转（正序 −2.6%、逆序 +0.2%）。8 个输出 token、60 个请求的
离线批处理下，这点差异落在调度噪声里。**因此不写“TTFT 降低 X%”“吞吐提升 X%”。**

## 5. 结论（必须原样保留边界）

1. **工程完成**：策略已在真实 vLLM + RTX 5060 + Qwen3-0.6B 上端到端跑通；
   TTFT、缓存命中率、wall 与吞吐指标均可复现地采集。
2. **正确性完成**：90 项自研 CPU 测试通过（策略 37 / 模拟器 23 / BlockPool stub 集成 14 /
   ghost 逻辑标识回归 8、候选成员等价性 8）；完整 vLLM 环境下官方 `test_prefix_caching.py` 的 10 个相关
   node 通过。该文件全量 253 项**没有完整跑完**：试跑前 15 项通过后，依赖
   `facebook/opt-125m` 权重的用例在离线环境 DNS 失败
   （`results/tests_prefix_official_network_blocked.log`），单例重试约 100 s。
3. **发现并修复一个真实设计缺陷**：2Q / ARC / PC2Q 的 ghost 历史按物理 `block_id`
   索引，槽位复用会造成误判与漏判；改为逻辑 `block_hash`（含 KV Cache Group 后缀）后，
   受限多会话命中率由“−7%”变为“+1%”，并有两条专门回归测试锁住该行为。
4. **性能结论是小幅正向但不足以支撑性能宣称**：全容量无差异；受限 `multi_session`
   命中率 +0.67%~+1.03%（确定性、双向一致），TTFT / 吞吐无可复现收益；
   PC2Q 相对普通 2Q **没有额外收益**（0.4500 vs 0.4501），自研评分项在本负载未体现价值。
5. **模拟与运行时方向一致、量级差一个数量级**：CPU 模拟器 multi_session
   block hit +7.97% / 重计算 token −5.59%，真实 GPU 命中率 +1.01%。
   差异可能来自调度器批处理、chunked prefill 与真实块生命周期；不做因果声称。
6. **简历表达应突出方法论**：端到端集成 + 顺序控制 A/B + 自己找出并修复标识缺陷 +
   如实报告“收益很小”，比编一个性能数字可信得多。


## 6. 复现命令

```bash
cd ~/vllm-opt/vllm-kv-cache
source /home/jhb/vllm-opt/.venv/bin/activate
export PYTHONPATH="$PWD"

./run_gpu_ab.sh          # 全容量，正序
./run_gpu_ab_small.sh    # 64 MiB，正序
./run_gpu_ab_small_rev.sh # 64 MiB，逆序

python benchmarks/kv_cache_eviction/summarize_gpu.py --tag-prefix gpu_ab
python benchmarks/kv_cache_eviction/summarize_gpu.py --tag-prefix small_ab
python benchmarks/kv_cache_eviction/summarize_gpu.py --tag-prefix small_ab_rev
```

离线批量之外，在线 Serving（`vllm serve` + `vllm bench serve`）与策略层 μs 级开销
见 `docs/07_profiling_and_serving.md`。
