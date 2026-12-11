# vLLM GPU Prefix Cache 淘汰策略优化（校招项目）

本目录是 `kv-cache-eviction` Git Worktree，基线 vLLM `4cc0dd4`（v0.35.0）。
**本文件与上游 `README.md` 分开，避免覆盖官方仓库文档。**

## 当前状态（2026-12-12）

| 状态 | 内容 |
| --- | --- |
| ✅ 阶段性成果 | 源码生命周期分析、LRU/2Q/ARC/PrefixCostAware-2Q 纯 Python 实现、64 项 CPU 测试、CPU Trace 模拟器与 60 行实验 CSV |
| ✅ 阶段性成果 | BlockPool 策略埋点 + Coordinator 参数透传 + touch request_id；真实 `block_pool.py` 经 stub 运行时验证 |
| ⏳ 计划 / 进行中 | cu132 完整 GPU 环境安装、官方 prefix cache 测试、RTX 5060 + Qwen3-0.6B 同容量 A/B 推理实验 |
| ❌ 尚未完成 | 真实 GPU 的 TTFT / 吞吐提升结论；上游 PR 合并 |

**不要把模拟器里的 +4.33% 多会话命中率写成“vLLM 性能提升 4.33%”。**
详见 `docs/05_status_and_resume.md`。

## 环境与隔离

```
WSL2 Ubuntu 22.04  ·  Python 3.12.16 (~/.venvs/vllm-kv-cache)  ·  uv 0.13.6
GPU: RTX 5060 Laptop 8GB  ·  Qwen3-0.6B 已在 ~/.cache/huggingface/hub
Worktree: ~/vllm-opt/vllm-kv-cache (kv-cache-eviction)
另一个项目: ~/vllm-opt/vllm-src (feature/jitserve-v1-integration)，互不干扰
```

固定版本矩阵见 `docs/00_environment.md`。cu132 而非 cu130：该提交的
commit-scoped wheel 索引只有 cu132。

## 快速复现（无需 GPU）

```bash
cd ~/vllm-opt/vllm-kv-cache
source ~/.venvs/vllm-kv-cache/bin/activate

# 1. 全部 CPU 测试：策略语义 + 模拟器 + 真实 BlockPool 埋点
python -m pytest tests/kv_cache_opt -q --confcutdir=tests/kv_cache_opt

# 2. CPU trace 实验（4 workload × 5 policy × 3 seed）
python benchmarks/kv_cache_eviction/run_simulation.py \
  --capacity 32 --n-requests 300 --seeds 1 2 3 --max-active 4 \
  --tag cpu_trace_final
python benchmarks/kv_cache_eviction/summarize.py
```

`--confcutdir` 用于跳过仓库根目录 `tests/conftest.py` 对 `tblib` 的依赖；
本项目测试只依赖 pytest，不安装整套 vLLM dev requirements。

## 启用策略（GPU 环境就绪后）

```bash
export VLLM_KV_EVICTION_POLICY=prefix_cost_2q   # lru | 2q | arc | prefix_cost_2q
```

不设置该变量时行为与原生 vLLM 完全一致。

## 目录

```
kv_cache_opt/            纯 Python 模拟器、workload、路径加载器
vllm/v1/core/eviction_policy.py   策略实现（真实 vLLM 集成点）
vllm/v1/core/block_pool.py        BlockPool 埋点（相对基线 +139 行）
tests/kv_cache_opt/      64 项 CPU 测试（含 stub 版 BlockPool 集成测试）
benchmarks/kv_cache_eviction/     run_simulation.py / summarize.py / results/
docs/                    环境、源码分析、集成、算法、实验、状态与简历
```

## 官方参考

- 基线提交：https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914
- BlockPool：https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/block_pool.py
- 安装文档：https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/docs/getting_started/installation/gpu.cuda.inc.md
- PR #40270（可插拔淘汰策略，未合并）：https://github.com/vllm-project/vllm/pull/40270
- PR #27539（Frequency/Cost-aware，未合并）：https://github.com/vllm-project/vllm/pull/27539
