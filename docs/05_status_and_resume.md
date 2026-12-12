# 05 · 成果分级、简历表达与验收

> **封版与增量**：算法逻辑冻结在 `df43a77027`（tag `v1.0-frozen`）；之后的提交只做
> **测量 + 语义等价的性能修补**（tag `v1.1-profiling`）：在线 Serving 压测、策略钩子
> μs 级 profiling、`candidates()` O(N) → `is_candidate()` O(1)。
> 以下四条红线在封版后不再变化：
> 不声称“已支持命令行参数配置”（配置只走构造函数 / 环境变量）、
> 不声称“官方全量回归通过”（仅相关 10 个 node 通过）、
> 不声称 PC2Q 有原创性或性能超越（它只是实验性变体，未优于普通 2Q）、
> 不声称在线 serving 有加速（并发 32/64 下策略间差异小于重复运行离散度）。

## 1. 三层状态（严格遵守，不得混写）

### A. 计划实现（尚未完成，不能写成成果）

- **策略配置接入官方规范**：当前只有 `BlockPool(eviction_policy=...)` 与
  `VLLM_KV_EVICTION_POLICY` 环境变量两个入口；`CacheConfig` / `EngineArgs` / CLI
  均无对应字段，`--kv-eviction-policy` **不存在**。对齐上游 PR #40270 的配置方式
  属于 Future Work，不能写成“已支持命令行参数配置”。
- 官方 `tests/v1/core/test_prefix_caching.py` **全量 253 项**回归：当前跑通与本项目相关的
  10 个 node（8 个 node id，`results/tests_prefix_official_nodes.log`）。全量文件试跑后
  前 15 项通过，随后依赖 `facebook/opt-125m` 权重的用例因离线 DNS 失败
  （`[Errno -3] Temporary failure in name resolution`），单例重试约 100 s，
  未跑完；证据 `results/tests_prefix_official_network_blocked.log`。**不得表述为“官方全量回归通过”。**
- 更长时间、多卡、多随机种子、request-rate 扫描下的统计显著性验证（在线 C=32/64 已测，
  但只有两档并发、单卡）。
- 任何“TTFT 降低 X%”“吞吐提升 X%”“已在生产验证”“已合并上游”的说法。
- 把模拟器中的 +7.97% 命中率提升迁移为同等量级的真实 GPU 性能收益（**只做到 +1%**）。

### B. 阶段性成果（已实现并有证据）

| 成果 | 证据 |
| --- | --- |
| 源码生命周期分析 | `docs/01_source_analysis.md`，含真实行号与状态图 |
| LRU / 2Q / ARC / PrefixCostAware-2Q 纯 Python 实现 | `vllm/v1/core/eviction_policy.py` |
| **90 项自研测试全通过**（策略 37 / 模拟器 23 / BlockPool 集成 14 / ghost 回归 8 / 候选等价性 8） | `results/tests_kv_cache_opt_final.log` |
| pinned 共享命中与双释放顺序回归 | `test_eviction_policy.py` + `test_blockpool_integration.py` |
| **ghost 逻辑标识修复**（`block_id` → `block_hash`）与两条关键回归 | `tests/kv_cache_opt/test_ghost_logical_identity.py` |
| BlockPool 策略埋点与默认兼容 | `block_pool.py` + stub 运行时集成测试 |
| CPU Trace 模拟器与 4 类 workload | `kv_cache_opt/simulator.py`、`workloads.py` |
| 60 行 CPU 实验数据与聚合（修复后重跑） | `results/cpu_trace_final.csv`、`docs/04_experiments.md` |
| cu132 GPU 环境安装与真实推理跑通 | `docs/00_environment.md` |
| TTFT / cache-hit 指标采集 | `run_vllm_bench.py` 启用 `disable_log_stats=False`，读 `first_token_latency` |
| 真实 RTX 5060 + Qwen3-0.6B A/B（修复后重跑） | `docs/06_gpu_experiments.md`、144 行 CSV、3 份 summary |
| **在线 Serving A/B**（native / 2Q / ARC × 并发 32/64，256 请求） | `docs/07_profiling_and_serving.md`、`results/serving/*.json`、`results/serving_summary.csv` |
| **策略层 μs 级 profiling**（每 100 次分配落一次快照） | `VLLM_KV_EVICTION_PROFILE=1`、`results/serving_profile/serve_*.log` 的 `POLICY_PROFILE` 行 |
| **热路径 O(N)→O(1)**：`candidates()` 35 µs → `is_candidate()` 0.07 µs | `benchmarks/.../bench_policy_overhead.py`、`results/policy_overhead_cpu.csv`、8 项等价性测试 |

### C. 最终完成成果

| 最终成果 | 证据与边界 |
| --- | --- |
| 可插拔策略端到端接入真实 vLLM | `VLLM_KV_EVICTION_POLICY` / `BlockPool` 构造参数可切换 native / 2q / arc / pc2q；真实推理日志。**配置层未接入 `CacheConfig`/`EngineArgs`/CLI** |
| 默认路径与官方行为兼容 | 官方 prefix cache 相关 10 个 node 通过；不设环境变量时走原生 free queue |
| 真实 GPU A/B 可复现 | 全容量 48 行 + 受限正序 48 行 + 受限逆序 48 行 CSV/JSON/log |
| 缺陷发现与修复闭环 | ghost 队列误用物理槽位 id：修复前受限 multi_session 命中率 −7%，修复后 +1%，正逆序与 3 seed 完全一致 |
| 诚实的性能结论 | 全容量策略不生效；受限 multi_session 命中率 +0.67%~+1.03%；TTFT/吞吐无可复现收益；PC2Q 未优于普通 2Q |
| 在线场景也被证伪 | 并发 32/64 下 2Q/ARC 的 TTFT/TPOT 差异小于重复运行离散度（±0.09~0.2 s），不声称在线加速 |
| 系统级开销可量化 | 策略层整轮 CPU 3.1–3.8 ms / 26 s ≈ 0.012%–0.015%；单次分配调用 6.2–7.7 µs；`on_hit`≈1.0 µs、`on_free`≈1.5–1.9 µs |
| 项目工程闭环 | 环境冻结、脚本、原始数据、汇总、文档、旧数据归档均落地；未合并上游 |

## 2. 简历可以写的版本（按当前证据）

> **vLLM GPU Prefix Cache 淘汰策略优化**｜基于 vLLM 0.35.0（4cc0dd4）二次开发
>
> - 分析 V1 `BlockPool` / `FreeKVCacheBlockQueue` 的 ref_cnt、free-list 与缓存索引生命周期，
>   定位“共享前缀被其他请求命中时 `ref_cnt > 0` 不产生策略信号”的语义缺口；
> - 实现可插拔淘汰策略层（LRU / 2Q / ARC，外加一个实验性 `PrefixCostAware-2Q` 变体），将命中热度
>   与可淘汰性解耦，接入 `BlockPool` 的 touch / free / evict 路径，默认 LRU 行为保持兼容
>   （策略经 `BlockPool` 构造参数或 `VLLM_KV_EVICTION_POLICY` 开启，未接入 `CacheConfig` / CLI）；
> - 发现并修复 ghost 历史误用物理 `block_id` 作键的设计缺陷（槽位复用时会把无关内容
>   误判成 ghost hit），改为逻辑 `block_hash`（含 KV Cache Group 后缀），并补两条回归测试；
> - 编写 90 项 CPU 测试（策略语义 / 模拟器生命周期 / 真实 `block_pool.py` stub 集成 / ghost 标识），
>   在完整 vLLM 环境中通过 10 个官方 prefix cache 相关测试（非全量 253 项）；
> - 在 RTX 5060 + Qwen3-0.6B 上完成 4 策略 × 4 负载 × 3 seed 的真实 A/B，并用正序/逆序控制
>   启动偏差；修复后受限多会话命中率相对原生 +0.67%~+1.03%（2Q / ARC，双向、逐 seed 一致），
>   但 TTFT 与吞吐无可复现收益；实验性 PC2Q 未优于普通 2Q，如实报告“收益很小”；
> - 补齐在线 Serving 验证：`vllm serve` + `vllm bench serve`，并发 32/64 各 256 请求，
>   采集 TTFT/TPOT/ITL 的 mean/std/P99；三种策略的差异小于重复运行离散度，不声称在线加速；
> - 给策略层加可选的 μs 级 profiling（`perf_counter_ns` 包裹钩子，按分配事件周期落快照）：
>   整轮 1024 请求策略层只花 3.1–3.8 ms（约占墙钟 0.015%），单次分配调用 6.2–7.7 µs；
>   并据此把热路径 `candidates()` 的 O(N) 集合复制改成 `is_candidate()` 的 O(1)
>   （2048 候选 35 µs → 0.07 µs），语义等价由 8 项随机事件流测试固定。

**不能写**：性能提升 30%、TTFT 降低 X%、O(1) amortized、已在 vLLM 主线合并、
已在生产验证、PC2Q 在真实 GPU 上显著提升命中率/吞吐、PC2Q 实现/复现了 PR #27539、
已支持 `--kv-eviction-policy` 等命令行参数、官方全量回归通过、
“在线 serving 吞吐/延迟有提升”。

### 2.1 面试口径：命中率 +1% 为什么 TTFT 不动

单请求 prefill 的边际成本（`vllm bench latency`，batch=1）：128→512 token 区间约
**15.7 µs/token**，固定开销约 19 ms（一次前向 + 采样）。

- 命中率 +1%、请求 256 token → 只省 **2.56 token** → 约 **0.04 ms**；
- 同一配置的 TTFT 实测 std 是 **90–195 ms**，重复运行均值差可达 **7–109 ms**；
- 也就是说信号比噪声小 3 个数量级。想在 TTFT 上看到 1% 变化，需要命中率提升
  **约 50 个百分点**，超出 8 GB 卡上淘汰策略的操作空间。

所以正确表述是“命中率小幅正向、延迟收益不可测”，而不是“优化失败”或“延迟也降了”。
细节与全部原始数据见 `docs/07_profiling_and_serving.md`。

## 3. 验收 Checklist

- [x] 项目二目录、分支、基线、venv 独立且可复现
- [x] 原生 LRU 行为与关键源码调用链有笔记
- [x] LRU / 2Q / ARC / PC2Q 单元测试通过（90 项）
- [x] `ref_cnt > 0` 共享命中热度更新有回归测试
- [x] ghost 队列使用逻辑 `block_hash`，并有误判/漏判两条回归测试
- [x] 策略接入 BlockPool，空闲队列与候选集合一致（CPU stub 验证）
- [x] Trace Simulator 覆盖 4 类负载
- [x] 同容量下记录 hit rate / recomputed tokens / CPU overhead（模拟器）
- [x] cu132 完整 GPU 环境安装与版本冻结
- [x] RTX 5060 + Qwen3-0.6B 真实推理跑通并采集 TTFT / cache hit
- [x] 全容量与受限容量 A/B，含正序/逆序控制，**修复后重跑 144 行**
- [x] 官方 prefix cache 相关 10 个 node 回归通过
- [x] 环境版本、命令、原始 CSV/日志、结论可复现（GPU 部分）
- [x] 在线 Serving A/B（native / 2Q / ARC × 并发 32/64），采集 TTFT/TPOT/ITL 的 mean/std/P99
- [x] 策略钩子 μs 级 profiling（真实 serving 内测得，含重复运行对照）
- [x] 热路径候选查询 O(N) → O(1)，并有 8 项等价性测试
- [ ] 官方 `test_prefix_caching.py` 全量 253 项（试跑卡在 `facebook/opt-125m` 网络依赖用例）
- [ ] 策略配置接入 `CacheConfig` / `EngineArgs` / CLI（Future Work，当前只有环境变量与构造参数）
- [ ] 多卡 / 更多 seed / request-rate 扫描的显著性验证
- [ ] 上游 PR 合并（不在本项目范围内）

## 4. 主要风险与止损

| 风险 | 应对 |
| --- | --- |
| cu132 完整依赖下载慢/失败 | 已重试成功并冻结 `environment.freeze.txt`；首次失败日志留档 |
| 预编译 wheel 与源码提交不匹配 | 锁 `4cc0dd4` + cu132；用 `PYTHONPATH` 强制导入 worktree；验收导入 `BlockPool` 与 `make_policy` |
| `vllm._C` 验收命令误导 | 该 build 实际模块为 `vllm._C_stable_libtorch`，不要写 `import vllm._C` |
| 策略关键路径开销 | 真实 serving 内测得：单次分配 6.2–7.7 µs、整轮占墙钟 0.012%–0.015%；热路径 `candidates()` 已换 O(1)，仍有确切数字可回答追问 |
| 自研 PC2Q 并非全面占优 | 多负载 + 正逆序对照；如实报告“PC2Q ≈ 2Q，未优于普通 2Q”，只作为实验性变体 |
| 引用了修复前的旧数据 | 旧 144 行已归档到 `results/archive_pre_ghost_fix/` 并标注不可引用 |
| 8GB 显存限制 | Qwen3-0.6B、64 MiB 受限 KV 预算、固定上下文；在线压测并发上限 64 |
| 范围膨胀 | 只做 Full Attention GPU Prefix Cache；Hybrid/offload/Scheduler 列为 Future Work |

## 5. 局限性与未来工作（算法封版 `df43a77027`，增量到 `v1.1-profiling`）

### 局限（写进文档，不写进简历当卖点）

| 维度 | 边界 |
| --- | --- |
| 配置接口 | 仅 `BlockPool(eviction_policy=...)` + `VLLM_KV_EVICTION_POLICY`；未接 `CacheConfig` / `EngineArgs` / CLI |
| 端到端收益 | 命中率 +0.67%~+1.03%（受限 multi_session）；在线 C=32/64 的策略差异小于重复运行离散度 |
| 算法定位 | 2Q / ARC 与 PR #40270 思路一致；PC2Q 评分公式不等同 PR #27539 的 `FrequencyCostEvictionPolicy`，且未超越 2Q |
| 测试覆盖 | 自研 90 项 + 官方相关 10 node；全量 253 项因 `facebook/opt-125m` 离线不可达未跑完 |
| 场景覆盖 | 单卡、0.6B 小模型；在线只测 C=32/64 两档、`--enforce-eager`；无多卡 TP、无更大模型、无生产流量 |

### Future Work（按优先级，均未实施）

1. `CacheConfig` 增加 `kv_eviction_policy`，`EngineArgs` 注册 `--kv-eviction-policy`，
   经 `VllmConfig` 下发到 `KVCacheCoordinator`，并补默认值 / 非法值回归（对齐 PR #40270）。
2. 离线化官方全量回归：为 `facebook/opt-125m` 依赖用例提供本地权重或 stub fixture，补齐 253 项。
3. 在线负载扫描：request-rate 扫描找排队拐点、更长前缀/输出、多批次重复以压缩噪声。
4. 多卡 / TP 与更大模型下每 rank `BlockPool` 状态一致性验证。
5. 整理上游 PR patch（当前未提交、未合并）。

**冻结范围**：不再新增 Hybrid KV Cache、CPU Offload、分布式淘汰等功能；新需求另开分支。
