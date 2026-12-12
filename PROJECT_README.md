# vLLM GPU Prefix Cache 淘汰策略优化（校招项目）

本目录是 `kv-cache-eviction` Git Worktree，基线 vLLM `4cc0dd4`（v0.35.0）。
**本文件与上游 `README.md` 分开，避免覆盖官方仓库文档。**

> **封版与增量说明（2026-12-12）**：算法逻辑冻结在 `df43a77027`，tag `v1.0-frozen`；
> 之后只做**测量**与不改变语义的性能修补（`tag v1.1-profiling`）：新增在线 Serving 压测、
> 策略钩子 μs 级 profiling，并把热路径的 `candidates()`（O(N) 集合复制）换成
> `is_candidate()`（O(1)），语义等价由 8 项新测试固定。
> 不再扩展 Hybrid KV Cache、CPU Offload、分布式多卡淘汰等新功能；未完成事项只登记为
> Future Work（见文末），不影响已给出的结论。简历与文档一律不声称“支持命令行参数配置”
> 或“官方全量回归通过”。

## 当前状态（2026-12-12，补齐在线 Serving 与 profilling 后）

| 状态 | 内容 |
| --- | --- |
| ✅ 已完成 | 源码生命周期分析、LRU/2Q/ARC 纯 Python 实现 + 实验性 `PrefixCostAware-2Q` 变体、**90 项自研测试** |
| ✅ 已完成 | BlockPool 策略埋点 + Coordinator 参数透传 + `touch(request_id=...)`；默认路径兼容 |
| ✅ 已完成 | **修复 ghost 队列误用物理 `block_id` 的设计缺陷**，ghost 历史改用逻辑 `block_hash`，并加 8 项回归测试 |
| ✅ 已完成 | cu132 GPU 环境安装、真实 vLLM + RTX 5060 + Qwen3-0.6B 推理跑通 |
| ✅ 已完成 | 全容量与受限容量真实 A/B（4 策略 × 4 负载 × 3 seed，正序+逆序控制），共 144 行 CSV，**修复后重跑** |
| ✅ 已完成 | **在线 Serving A/B**（`vllm serve` + `vllm bench serve`，native/2Q/ARC × 并发 32/64），采集 TTFT/TPOT/ITL 的 mean/std/P99 |
| ✅ 已完成 | **策略层 μs 级 profiling**：单次分配调用 6.2–7.7 µs，整轮占端到端 0.012%–0.015% |
| ✅ 已完成 | 热路径 `candidates()` O(N) → `is_candidate()` O(1)（2048 候选：35 µs → 0.07 µs），8 项等价性测试 |
| ✅ 已完成 | 官方 `test_prefix_caching.py` 相关 10 个 node 回归通过 |
| ⚠️ 结论 | 受限 `multi_session` 命中率相对 native **+0.67%~+1.03%（确定性、双向一致）**；TTFT/吞吐无可复现收益；2Q/ARC 是唯一可落地的正向结果，实验性 PC2Q 未优于普通 2Q |
| ⚠️ 在线结论 | 并发 32/64 下三种策略的 TTFT/TPOT 差异小于重复运行离散度（±0.09~0.2 s），**不声称在线加速** |
| ❌ 未完成 | 官方该文件全量 253 项（试跑卡在需要 `facebook/opt-125m` 的用例，离线 DNS 失败）、策略配置接入 `CacheConfig`/`EngineArgs`/CLI、多卡 / 更多 seed / request-rate 扫描、上游 PR 合并（均见文末 Future Work） |

**不要把模拟器里的 +7.97% 多会话命中率写成“vLLM 性能提升 7.97%”。**
真实 GPU 结果见 `docs/06_gpu_experiments.md`，状态与简历表达见 `docs/05_status_and_resume.md`。
修复前（ghost 按 block_id 索引）的旧数据归档在
`benchmarks/kv_cache_eviction/results/archive_pre_ghost_fix/`，**不可引用**。

## 环境与隔离

```
WSL2 Ubuntu 22.04  ·  Python 3.12.16
CPU venv: /home/jhb/.venvs/vllm-kv-cache   （pytest 9.2.0）
GPU venv: /home/jhb/vllm-opt/.venv         （vLLM 0.35.0+precompiled, torch 2.14.0+cu132）
GPU: RTX 5060 Laptop 8GB  ·  模型: /home/jhb/huggingface/Qwen3-0.6B
Worktree: /home/jhb/vllm-opt/vllm-kv-cache (kv-cache-eviction)
另一个项目: /home/jhb/vllm-opt/vllm-src (feature/jitserve-v1-integration)，互不干扰
```

固定版本矩阵见 `docs/00_environment.md`。cu132 而非 cu130：该提交的
commit-scoped wheel 索引只有 cu132。

## 快速复现：CPU（无需 GPU）

```bash
cd ~/vllm-opt/vllm-kv-cache
source /home/jhb/.venvs/vllm-kv-cache/bin/activate

# 1. 90 项自研测试：策略语义 + 模拟器 + 真实 BlockPool 埋点 + ghost 标识回归
python -m pytest tests/kv_cache_opt -q --confcutdir=tests/kv_cache_opt

# 2. CPU trace 实验（4 workload × 5 policy × 3 seed）
python benchmarks/kv_cache_eviction/run_simulation.py \
  --capacity 32 --n-requests 300 --seeds 1 2 3 --max-active 4 \
  --tag cpu_trace_final
python benchmarks/kv_cache_eviction/summarize.py
```

`--confcutdir` 用于跳过仓库根目录 `tests/conftest.py` 对 `tblib` 的依赖。

## 快速复现：真实 GPU A/B

```bash
cd ~/vllm-opt/vllm-kv-cache
source /home/jhb/vllm-opt/.venv/bin/activate
export PYTHONPATH="$PWD"

./run_gpu_ab.sh           # 全容量，正序
./run_gpu_ab_small.sh     # 64 MiB KV cache，正序
./run_gpu_ab_small_rev.sh # 64 MiB KV cache，逆序（控制启动偏差）

python benchmarks/kv_cache_eviction/summarize_gpu.py --tag-prefix gpu_ab
python benchmarks/kv_cache_eviction/summarize_gpu.py --tag-prefix small_ab
python benchmarks/kv_cache_eviction/summarize_gpu.py --tag-prefix small_ab_rev
```

## 快速复现：在线 Serving 与策略层 Profiling

```bash
cd ~/vllm-opt/vllm-kv-cache
source /home/jhb/vllm-opt/.venv/bin/activate
export PYTHONPATH="$PWD"

./run_serving_ab.sh 32 64        # native / 2q / arc，各起一次服务，采 TTFT/TPOT/P99
./run_serving_profile.sh 64      # 2q / arc 重复跑，开 VLLM_KV_EVICTION_PROFILE=1

python benchmarks/kv_cache_eviction/summarize_serving.py      # 汇成一张表
python benchmarks/kv_cache_eviction/bench_policy_overhead.py  # CPU 微基准：ns/次
```

profiling 打开后，引擎日志里每 100 次分配会有一行
`POLICY_PROFILE {"hooks": {...}, "per_step_us": ..., "steps": ...}`；
取最后一行即为累计值。默认不设置该变量时零开销。结果分析见
`docs/07_profiling_and_serving.md`。

官方回归子集：

```bash
PYTHONPATH="$PWD" python -m pytest -q --confcutdir=tests/v1/core \
  tests/v1/core/test_prefix_caching.py::test_reset_prefix_cache \
  tests/v1/core/test_prefix_caching.py::test_prefix_cache_stats_disabled \
  tests/v1/core/test_prefix_caching.py::test_maybe_evict_cached_block \
  tests/v1/core/test_prefix_caching.py::test_null_parent_block_hash \
  tests/v1/core/test_prefix_caching.py::test_block_removed_event_group_idx \
  tests/v1/core/test_prefix_caching.py::test_emit_cached_block_events \
  tests/v1/core/test_prefix_caching.py::test_emit_cached_block_events_disabled \
  tests/v1/core/test_prefix_caching.py::test_emit_cached_block_events_zero_cached
```

## 启用策略

```bash
export VLLM_KV_EVICTION_POLICY=prefix_cost_2q   # 2q | arc | prefix_cost_2q；native/空值关闭
```

不设置该变量时行为与原生 vLLM 完全一致。注意该 precompiled build 的扩展模块是
`vllm._C_stable_libtorch`，不是 `vllm._C`。

**配置入口现状（封版时的事实）**：策略只有两个入口——`BlockPool(eviction_policy=...)`
构造参数，或 `VLLM_KV_EVICTION_POLICY` 环境变量（在 `BlockPool.__init__` 里读取）。
**尚未接入** `CacheConfig`、`EngineArgs` 或命令行参数，因此 `vllm serve --kv-eviction-policy=2q`
这类写法**不存在**；参数可经 `KVCacheCoordinator` 透传，但上游配置层没有对应字段。
不要在任何文档或简历里声称“已支持命令行参数配置”，接入方式见文末 Future Work 第 1 条。

## 局限性与未来工作（封版后不再扩展功能）

### 已确认的局限

| 局限 | 事实 |
| --- | --- |
| 配置未接入官方规范 | 仅构造函数参数 + 环境变量；未进 `CacheConfig` / `EngineArgs` / CLI（上游 PR #40270 的做法） |
| 端到端收益未证明 | 离线 144 组 A/B 与在线 C=32/64 压测都没有可复现的 TTFT/吞吐收益；命中率只有 +0.67%~+1.03% |
| 在线场景仍受限 | 已有在线 Serving 压测，但只有单卡、C=32/64 两档、无 request-rate 扫描、无多卡 TP、无生产流量 |
| 官方全量测试未跑通 | `test_prefix_caching.py` 全量 253 项，只有相关 10 个 node 通过；其余卡在 `facebook/opt-125m` 的离线下载 |
| 算法非原创 | 可插拔框架与 LRU/2Q/ARC 已在 PR #40270；frequency×cost 已在 PR #27539。PC2Q 只是实验性变体，评分公式不等同于 `FrequencyCostEvictionPolicy`，且未优于普通 2Q |

### Future Work（均未实施，按优先级）

1. **接入 `CacheConfig` / `EngineArgs` / CLI**：`CacheConfig` 增加 `kv_eviction_policy` 字段，
   `EngineArgs` 注册 `--kv-eviction-policy`，经 `VllmConfig` 传到 `KVCacheCoordinator`，
   再补 config 解析、默认值与非法值回归测试（对齐 PR #40270 的配置方式）。
2. **离线环境跑通官方全量回归**：为依赖 `facebook/opt-125m` 的用例提供本地权重或
   `HF_HUB_OFFLINE` 下的 stub fixture，补齐 253 项。
3. **在线负载扫描**：固定并发改为 request-rate 扫描（找排队拐点）、更大前缀、更长输出，
   并加入 `--num-iters` 重复批次来压缩 run-to-run 噪声。
4. **多卡 / TP 与更大模型**：确认每 rank 独立 `BlockPool` 时策略状态一致。
5. **上游 PR**：整理为可评审 patch（当前未提交、未合并）。

**明确不做**（控制范围）：Hybrid KV Cache（Mamba / 混合层）淘汰、CPU Offload 分层淘汰、
分布式全局淘汰——这些要改 KV cache 布局与调度，不在本项目 Full Attention GPU
prefix cache 的范围内。

## 目录

```
kv_cache_opt/            纯 Python 模拟器、workload、路径加载器
vllm/v1/core/eviction_policy.py   策略实现（自研文件：策略本体 + O(1) 候选查询）
vllm/v1/core/block_pool.py        BlockPool 埋点 + 可选 profiling（官方文件）
tests/kv_cache_opt/      90 项自研测试（stub 集成 / ghost 标识 / 候选等价性）
benchmarks/kv_cache_eviction/     CPU/GPU/在线 serving 脚本、summarizer、results/
docs/00..07              环境、源码分析、集成、算法、CPU/GPU 实验、状态与简历、在线 profiling
```

相对基线 `4cc0dd4`：改动 **3 个官方文件**（`block_pool.py` +144、`kv_cache_coordinator.py` +4、
`single_type_kv_cache_manager.py` 4 行），另加 **1 个新增自研文件** `eviction_policy.py`（843 行），
共 991 插入 / 4 删除。

## 官方参考

- 基线提交：https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914
- BlockPool：https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/block_pool.py
- 安装文档：https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/docs/getting_started/installation/gpu.cuda.inc.md
- PR #40270（可插拔淘汰策略，未合并）：https://github.com/vllm-project/vllm/pull/40270
- PR #27539（Frequency/Cost-aware，未合并）：https://github.com/vllm-project/vllm/pull/27539
