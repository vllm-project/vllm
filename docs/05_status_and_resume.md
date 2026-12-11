# 05 · 成果分级、简历表达与验收

## 1. 三层状态（严格遵守，不得混写）

### A. 计划实现（尚未完成，不能写成成果）

- RTX 5060 + Qwen3-0.6B 的真实 vLLM 推理 A/B 实验与 TTFT / 吞吐统计。
- 官方 `tests/v1/core/test_prefix_caching.py` 在完整 vLLM 环境下的回归。
- `environment.freeze.txt`、真实 GPU 原始 CSV/日志、结果图。
- 任何“性能提升 X%”“已在生产验证”“已合并上游”的说法。

### B. 阶段性成果（已实现并有证据）

| 成果 | 证据 |
| --- | --- |
| 源码生命周期分析 | `docs/01_source_analysis.md`，含真实行号与状态图 |
| LRU / 2Q / ARC / PrefixCostAware-2Q 纯 Python 实现 | `vllm/v1/core/eviction_policy.py` |
| 64 项 CPU 测试全通过 | `python -m pytest tests/kv_cache_opt -q --confcutdir=tests/kv_cache_opt` |
| pinned 共享命中与双释放顺序回归 | `test_eviction_policy.py` + `test_blockpool_integration.py` |
| BlockPool 策略埋点与默认兼容 | `block_pool.py` + 10 项 stub 运行时集成测试 |
| CPU Trace 模拟器与 4 类 workload | `kv_cache_opt/simulator.py`、`workloads.py` |
| 60 行实验数据与聚合 | `results/cpu_trace_final.csv`、`summarize.py`、`docs/04_experiments.md` |

### C. 最终完成成果（当前为空）

只有完成 A 中的 GPU 实验与官方测试回归，并把真实数字写入结果文件后，
才能在本节填写“最终完成成果”。**当前不得声称项目已最终完成。**

## 2. 简历可以写的版本（按当前证据）

> **vLLM GPU Prefix Cache 淘汰策略优化**｜基于 vLLM 0.35.0（4cc0dd4）二次开发
>
> - 分析 V1 `BlockPool` / `FreeKVCacheBlockQueue` 的 ref_cnt、free-list 与缓存索引生命周期，
>   定位“共享前缀被其他请求命中时 `ref_cnt > 0` 不产生策略信号”的语义缺口；
> - 实现可插拔淘汰策略层（LRU / 2Q / ARC / 自研 PrefixCostAware-2Q），将命中热度与可淘汰性解耦，
>   并接入 `BlockPool` 的 touch / free / evict 路径，默认 LRU 行为保持兼容；
> - 编写 64 项 CPU 单元测试（含真实 `block_pool.py` 的 stub 运行时验证），覆盖并发共享命中、
>   双释放顺序、ghost 有界与随机操作不变量；
> - 构建可复现的块级 Trace 模拟器与 4 类负载（共享前缀 / 突发扫描 / 多会话 / 阶段切换），
>   在 3 seed × 5 策略 × 4 负载的对照中，多会话偏斜负载下重计算 token 均值下降约 3%（**模拟结果**）。

**不能写**：性能提升 30%、O(1) amortized、已在 vLLM 主线合并、TTFT 降低 X%。

## 3. 验收 Checklist

- [x] 项目二目录、分支、基线、venv 独立且可复现
- [x] 原生 LRU 行为与关键源码调用链有笔记
- [x] LRU / 2Q / ARC 单元测试通过
- [x] `ref_cnt > 0` 共享命中热度更新有回归测试
- [x] 策略接入 BlockPool，空闲队列与候选集合一致（CPU stub 验证）
- [x] Trace Simulator 覆盖 4 类负载
- [x] 同容量下记录 hit rate / recomputed tokens / CPU overhead（模拟器）
- [ ] RTX 5060 + Qwen3-0.6B 至少一轮真实推理对比
- [ ] 环境版本、命令、原始 CSV、日志、结论可复现（GPU 部分）

## 4. 主要风险与止损

| 风险 | 应对 |
| --- | --- |
| cu132 完整依赖下载慢/失败 | 保持 CPU 阶段成果完整；日志留档；不并行重复安装 |
| 预编译 wheel 与源码提交不匹配 | 锁 4cc0dd4 + cu132；导入 `vllm._C` 验收 |
| 策略关键路径开销 | 已测模拟器事件开销；真实环境测 hit/free/victim 时间；无收益则缩小设计 |
| 自研策略并非全面占优 | 多负载对照；如实报告 ARC 在部分负载劣于 LRU |
| 8GB 显存限制 | Qwen3-0.6B、低 block 容量、固定上下文 |
| 范围膨胀 | 只做 Full Attention GPU Prefix Cache；Hybrid/offload/Scheduler 列为 Future Work |
