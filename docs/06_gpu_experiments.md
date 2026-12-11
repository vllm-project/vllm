# 06 · 真实 GPU 实验：设计、结果与结论

状态：**已完成（2026-12-12）**。本文只记录真实运行过的结果；模拟结果见 `04_experiments.md`。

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
| 指标提取 smoke | `metric_smoke2` | 1 case，TTFT 20/20 | `vllm_metric_smoke2.json` |
| 全容量 A/B | `gpu_ab` | 4 policy × 4 workload × 3 seed = 48 行 | `vllm_gpu_ab_*.csv`、`gpu_ab_summary.md/json` |
| 受限容量 A/B（正序） | `small_ab` | 48 行 | `vllm_small_ab_*.csv`、`small_ab_summary.md/json` |
| 受限容量 A/B（逆序） | `small_ab_rev` | 48 行 | `vllm_small_ab_rev_*.csv`、`small_ab_rev_summary.md/json` |

原始 stdout/stderr 日志分别保存为对应 `results/<tag>.log`。

## 4. 结果

### 4.1 全容量：无缓存压力，不能得出策略收益

自动 KV 预算下缓存容量足够大，四种策略在四类 workload 上的 cache hit rate **完全一致**：

| workload | native / 2q / ARC / PC2Q cache hit rate |
| --- | ---: |
| shared | 0.8424 |
| scan | 0.0000 |
| multi_session | 0.7607 |
| mixed | 0.4660 |

因此该轮里 TTFT / wall 的百分比变化不能归因于淘汰策略。例如 shared 上三个自定义策略
的 TTFT p50 相对 native 低 20% 左右，但命中率完全没变，且 native 是第一轮冷启动；
这更像启动顺序/调度波动。**不写成性能提升。**

### 4.2 受限容量：命中率差异稳定，且对自研策略不利

在 64 MiB / 576 tokens 下，`multi_session` 出现真实缓存压力。native 基线命中率为
**0.4455**；正序与逆序两轮中，各策略命中率完全一致，说明命中率差异不是顺序偏差：

| policy | 正序命中率 | 逆序命中率 | 相对 native |
| --- | ---: | ---: | ---: |
| native | 0.4455 | 0.4455 | — |
| 2q | 0.4198 | 0.4198 | −5.96% |
| arc | 0.4283 | 0.4283 | −3.80% |
| prefix_cost_2q | 0.4152 | 0.4152 | −7.02% |

`shared` 与 `mixed` 的命中率仍完全相同；`scan` 全为 0。也就是说，真实 GPU 上
`PrefixCostAware-2Q` **没有提升**命中率，在受限多会话负载下反而下降约 7%。

### 4.3 时间指标：方向随启动顺序翻转，不能声称稳定收益

以 `multi_session` 的 PC2Q 为例：

| 轮次 | TTFT p50 相对 native | wall 相对 native |
| --- | ---: | ---: |
| 正序（native 先启动） | −0.31% | −0.18% |
| 逆序（native 后启动） | +1.96% | +1.63% |

`shared` 上 PC2Q 的 TTFT p50 从正序 +0.72% 变为逆序 −6.89%。这类符号翻转说明
离线批处理下的 TTFT/wall 对引擎启动顺序、CUDA 缓存与调度非常敏感；3 个 seed 不足以
支撑“TTFT 降低 X%”的结论。

## 5. 结论（必须原样保留边界）

1. **工程完成**：策略已在真实 vLLM + RTX 5060 + Qwen3-0.6B 上端到端跑通；
   TTFT、缓存命中率、wall 与吞吐指标均可复现地采集。
2. **正确性完成**：64 项自研 CPU 测试通过；完整 vLLM 环境下官方
   `test_prefix_caching.py` 的 10 个相关 node（含 `test_reset_prefix_cache`、
   `test_maybe_evict_cached_block`、BlockRemoved / cached-block events 参数化用例）通过。
3. **性能结论为负/中性**：真实 GPU A/B 不支持“PC2Q 提升 TTFT 或吞吐”的说法；
   在受限多会话负载下，PC2Q 的 cache hit rate 相对 native 下降约 7%。
4. **模拟与运行时不一致**：CPU 模拟器在 multi_session 报告 block hit +4.33%、
   重计算 token −3.04%，但真实运行未复现。差异可能来自 vLLM 的调度器批处理、
   chunked prefill、hash group、preemption 与真实块生命周期；本项目没有进一步声称因果。
5. **简历表达应突出方法论**：端到端集成 + 顺序控制 A/B + 如实报告负结果，
   比声称一个未经验证的性能数字更可信。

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
