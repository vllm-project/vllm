# 04 · CPU Trace 实验：阶段性成果

状态：**阶段性成果（已实测，ghost 标识修复后重跑）**。以下是本项目自己的合成 trace
与块级模拟器结果，**不是**真实 vLLM/RTX 5060 的 TTFT 或吞吐提升。所有数字来自
`benchmarks/kv_cache_eviction/results/cpu_trace_final.csv`（当前代码，2026-12-12
ghost 逻辑标识修复后重跑 60 行）。

> ghost 队列从 `block_id` 改为 `block_hash` 后，本文件的数字全部变化（此前
> multi_session 重计算 token 相对基线为 −3.04%，现在是 −5.59%）。修复前的数据
> 归档在 `results/archive_pre_ghost_fix/`，**不可引用**。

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
| shared | native_lru / lru / 2q / arc / pc2q | 0.6621 | 0.7455 | 19600 |
| scan | native_lru | 0.1653 | 0.2285 | 40192 |
| scan | 2q / arc / prefix_cost_2q | 0.1660 | 0.2294 | 40144 |
| multi_session | native_lru | 0.3755 | 0.4122 | 28980 |
| multi_session | 2q | 0.4034 | 0.4429 | 27467 |
| multi_session | arc | 0.4055 | 0.4452 | 27353 |
| multi_session | prefix_cost_2q | **0.4054** | **0.4451** | **27360** |
| mixed | native_lru | 0.4779 | 0.5775 | 24336 |
| mixed | 2q / arc / prefix_cost_2q | 0.4797 | 0.5796 | 24216 |

### PrefixCostAware-2Q 相对原生 LRU 的均值变化

| workload | block hit | token hit | recomputed tokens |
| --- | ---: | ---: | ---: |
| shared | +0.00% | +0.00% | 0.00% |
| scan | +0.40% | +0.40% | −0.12% |
| multi_session | **+7.97%** | **+7.97%** | **−5.59%** |
| mixed | +0.36% | +0.36% | −0.49% |

## 3. 解释与边界（必须随结果一起引用）

1. `shared` 负载中共享前缀完全放得下，所有策略等价 —— 这是**预期结果**，
   不能拿来宣称策略优势。
2. `scan` 单个 seed 结构相同（只有 unique tag 随 seed 变化），3 个 seed 的结果完全一致；
   这里的 +0.40% 只能算**微弱指示**，不足以证明 scan-resistant 收益。
3. `multi_session` 是唯一稳定获益的负载。逐 seed 的重计算 token（native → pc2q）：
   seed1 29596 → 28036、seed2 28820 → 27440、seed3 28524 → 26604，
   三个 seed 方向一致（−5.3% / −4.8% / −6.7%）。收益来源是热点会话前缀被
   probationary admission 与链位置权重保护；这是**模拟环境中的算法结果**。
4. 修复 ghost 标识后，2Q / ARC / PC2Q 在 multi_session 上一起变好
   （27467 / 27353 / 27360，基线 28980），而 **PC2Q 相对普通 2Q 没有额外收益**
   （27360 vs 27467，差距在本 trace 的噪声范围内）。如实记录：这是本项目
   自研策略最弱的一环 —— 链价值权重与 token cost 权重在这类负载上没有拉开差距。
5. CPU 事件开销（模拟器内 `perf_counter` 计时，含计时器本身成本）：
   原生 LRU hit 约 0.12–0.15 µs，PC2Q hit 约 0.79–1.44 µs、victim 约 1.05–1.51 µs。
   即策略元数据维护有明显额外开销；真实 GPU 的端到端 A/B 见 `06_gpu_experiments.md`，
   其中未观察到稳定的 TTFT / 吞吐收益。
6. 因此当前可以写的结论是：
   “在块级 CPU 模拟器的多会话偏斜负载下，2Q 类准入使重计算 token 下降约 5–6%
   （3 seed 均值），但自研 PC2Q 相对普通 2Q 无显著优势”；
   **不能**写成“vLLM 推理性能提升 5%”或“TTFT 降低 5%”。

## 4. 数据完整性

- 全部 60 行运行都通过 `SimPool.validate()`：free queue 与策略候选集合一致、
  无重复/负数 ref_cnt、ghost history 与 lazy heap 有界。
- 单元测试：90 项全部通过（策略语义 37、模拟器 23、BlockPool stub 集成 14、
  ghost 逻辑标识回归 8、候选成员等价性 8）。
- 原始 CSV/JSON 已保存在 `benchmarks/kv_cache_eviction/results/`；
  不提交大文件，结果集当前规模很小（<100 KB）。
