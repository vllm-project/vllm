# 05 · 成果分级、简历表达与验收

## 1. 三层状态（严格遵守，不得混写）

### A. 计划实现（尚未完成，不能写成成果）

- 把 CPU 模拟器中的 multi_session 收益迁移为真实 GPU 性能收益（**当前未做到**）。
- 官方 `tests/v1/core/test_prefix_caching.py` **全量 253 项**回归（当前只跑通了与本项目
  相关的 10 个 node，详见 `benchmarks/kv_cache_eviction/results/tests_prefix_official_nodes.log`）。
- 更长时间、多卡、多随机种子、在线 serving 场景下的统计显著性验证。
- 任何“TTFT 降低 X%”“吞吐提升 X%”“已在生产验证”“已合并上游”的说法。

### B. 阶段性成果（已实现并有证据）

| 成果 | 证据 |
| --- | --- |
| 源码生命周期分析 | `docs/01_source_analysis.md`，含真实行号与状态图 |
| LRU / 2Q / ARC / PrefixCostAware-2Q 纯 Python 实现 | `vllm/v1/core/eviction_policy.py` |
| 64 项自研测试全通过 | `benchmarks/kv_cache_eviction/results/tests_kv_cache_opt_final.log` |
| pinned 共享命中与双释放顺序回归 | `test_eviction_policy.py` + `test_blockpool_integration.py` |
| BlockPool 策略埋点与默认兼容 | `block_pool.py` + stub 运行时集成测试 |
| CPU Trace 模拟器与 4 类 workload | `kv_cache_opt/simulator.py`、`workloads.py` |
| 60 行 CPU 实验数据与聚合 | `results/cpu_trace_final.csv`、`summarize.py`、`docs/04_experiments.md` |
| cu132 GPU 环境安装与真实推理跑通 | `docs/00_environment.md`、`results/metric_smoke2.json` |
| TTFT / cache-hit 指标采集修复 | `run_vllm_bench.py` 启用 `disable_log_stats=False` |
| 真实 RTX 5060 + Qwen3-0.6B A/B 实验 | `docs/06_gpu_experiments.md`、144 行 CSV、3 份 summary |

### C. 最终完成成果（当前已可填写，但性能结论是负/中性）

| 最终成果 | 证据与边界 |
| --- | --- |
| 可插拔策略端到端接入真实 vLLM | `VLLM_KV_EVICTION_POLICY` 可切换 native / 2q / arc / pc2q；真实推理日志 |
| 默认路径与官方行为兼容 | 官方 prefix cache 相关 10 个 node 通过；不设环境变量时走原生 free queue |
| 真实 GPU A/B 可复现 | 全容量 48 行 + 受限正序 48 行 + 受限逆序 48 行 CSV/JSON/log |
| 诚实的性能结论 | 全容量无差异；受限 multi_session 下 PC2Q hit rate 相对 native **下降约 7%**；TTFT/wall 变化随顺序翻转，**不能声称稳定收益** |
| 项目工程闭环 | 环境冻结、脚本、原始数据、汇总、文档均落地；未合并上游 |

## 2. 简历可以写的版本（按当前证据）

> **vLLM GPU Prefix Cache 淘汰策略优化**｜基于 vLLM 0.35.0（4cc0dd4）二次开发
>
> - 分析 V1 `BlockPool` / `FreeKVCacheBlockQueue` 的 ref_cnt、free-list 与缓存索引生命周期，
>   定位“共享前缀被其他请求命中时 `ref_cnt > 0` 不产生策略信号”的语义缺口；
> - 实现可插拔淘汰策略层（LRU / 2Q / ARC / 自研 PrefixCostAware-2Q），将命中热度与可淘汰性解耦，
>   并接入 `BlockPool` 的 touch / free / evict 路径，默认 LRU 行为保持兼容；
> - 编写 64 项 CPU 测试，并在完整 vLLM 环境中通过 10 个官方 prefix cache / BlockPool 相关测试；
> - 构建可复现的块级 Trace 模拟器与 4 类负载；模拟器中多会话偏斜负载重计算 token 下降约 3%
>   （**仅模拟结果**）；
> - 在 RTX 5060 + Qwen3-0.6B 上完成 4 策略 × 4 负载 × 3 seed 的真实 A/B，并用正序/逆序控制
>   启动偏差；发现受限多会话场景下自研策略命中率反而下降约 7%，如实报告负结果，
>   不把模拟器收益误写成推理性能提升。

**不能写**：性能提升 30%、TTFT 降低 X%、O(1) amortized、已在 vLLM 主线合并、
已在生产验证、PC2Q 在真实 GPU 上提升命中率/吞吐。

## 3. 验收 Checklist

- [x] 项目二目录、分支、基线、venv 独立且可复现
- [x] 原生 LRU 行为与关键源码调用链有笔记
- [x] LRU / 2Q / ARC 单元测试通过
- [x] `ref_cnt > 0` 共享命中热度更新有回归测试
- [x] 策略接入 BlockPool，空闲队列与候选集合一致（CPU stub 验证）
- [x] Trace Simulator 覆盖 4 类负载
- [x] 同容量下记录 hit rate / recomputed tokens / CPU overhead（模拟器）
- [x] cu132 完整 GPU 环境安装与版本冻结
- [x] RTX 5060 + Qwen3-0.6B 真实推理跑通并采集 TTFT / cache hit
- [x] 全容量与受限容量 A/B，含正序/逆序控制
- [x] 官方 prefix cache 相关 10 个 node 回归通过
- [x] 环境版本、命令、原始 CSV/日志、结论可复现（GPU 部分）
- [ ] 官方 `test_prefix_caching.py` 全量回归
- [ ] 在线 serving / 多卡 / 更多 seed 的显著性验证
- [ ] 上游 PR 合并（不在本项目范围内）

## 4. 主要风险与止损

| 风险 | 应对 |
| --- | --- |
| cu132 完整依赖下载慢/失败 | 已重试成功并冻结 `environment.freeze.txt`；首次失败日志留档 |
| 预编译 wheel 与源码提交不匹配 | 锁 `4cc0dd4` + cu132；用 `PYTHONPATH` 强制导入 worktree；验收导入 `BlockPool` 与 `make_policy` |
| `vllm._C` 验收命令误导 | 该 build 实际模块为 `vllm._C_stable_libtorch`，不要写 `import vllm._C` |
| 策略关键路径开销 | 模拟器已测事件开销；真实 A/B 未观察到稳定时间收益，不作为卖点 |
| 自研策略并非全面占优 | 多负载 + 正逆序对照；如实报告真实 GPU 命中率下降 |
| 8GB 显存限制 | Qwen3-0.6B、64 MiB 受限 KV 预算、固定上下文 |
| 范围膨胀 | 只做 Full Attention GPU Prefix Cache；Hybrid/offload/Scheduler 列为 Future Work |
