# 02 · BlockPool 集成说明

状态：**代码已实现；CPU stub 与真实 vLLM GPU 运行时均已验证，性能结论见 `06_gpu_experiments.md`**。

## 1. 修改清单（相对 4cc0dd4）

| 文件 | 修改 |
| --- | --- |
| `vllm/v1/core/eviction_policy.py` | 新增：纯标准库策略实现（LRU / 2Q / ARC / PrefixCostAware-2Q）与工厂 |
| `vllm/v1/core/block_pool.py` | 新增可选 `eviction_policy` / `eviction_policy_kwargs` 构造参数；`_policy_access`、`_take_free_blocks`；在 `cache_full_blocks`、`touch`、`free_blocks`、`_maybe_evict_cached_block`、`reset_prefix_cache` 中埋点 |
| `vllm/v1/core/kv_cache_coordinator.py` | 参数透传到 `BlockPool` |
| `vllm/v1/core/single_type_kv_cache_manager.py` | `block_pool.touch(..., request_id=request_id)`，使同一请求的重复 lookup 不被当成多次复用 |

默认路径完全兼容：`eviction_policy=None` 时 `_take_free_blocks` 直接调用原生
`free_block_queue.popleft_n()`，所有策略对象为 `None`，行为与基线一致。

## 2. 事件语义映射

| vLLM 事件 | 策略调用 | 约束 |
| --- | --- | --- |
| `cache_full_blocks` 写入新 hash | 记录 `_policy_meta`（token_cost / prefix_position / chain_length / request_id） | 只为 cost model 提供输入，不改变原生索引 |
| `touch(blocks, request_id)` 命中 | `on_hit`；若原 `ref_cnt == 0` 再 `on_pin` | **即使 `ref_cnt > 0` 也调用 `on_hit`** —— 这是并发共享命中修复 |
| `free_blocks` 归零且仍有 hash | `on_free` | 只有 `ref_cnt` 归零才加入候选集合 |
| `_maybe_evict_cached_block` | `on_evict` | 由 `_policy_evicted_ids` 去重，避免一次淘汰发两次事件 |
| `reset_prefix_cache` | `reset()` + 清空元数据 | 策略候选与 ghost 全部清空 |
| `get_new_blocks` | `_take_free_blocks` 询问策略 victim | 未缓存块仍在队首优先复用，保持原生局部性 |

## 3. 启用方式

```bash
# 方式 A：环境变量（无需改动 VllmConfig）
export VLLM_KV_EVICTION_POLICY=prefix_cost_2q

# 方式 B：代码构造
pool = BlockPool(..., eviction_policy="2q",
                 eviction_policy_kwargs={"ghost_multiplier": 2})
```

可用名称：`lru`、`2q`、`arc`、`prefix_cost_2q` / `pc2q`；
`none` / `native` / `native_lru` 或空值表示关闭（默认）。

## 4. 验证方式与边界

- `tests/kv_cache_opt/test_blockpool_integration.py`：注入最小依赖 stub 后
  **加载真实的修改版 `block_pool.py`**，验证默认 LRU 顺序、四种策略下
  free queue 与策略候选集合一致、pinned 双请求命中、request_id 去重、
  reset 清空。共 10 项集成测试通过。
- 该 stub 测试使用的是简化的 free-queue，**不等价于 vLLM 官方
  `test_prefix_caching.py`**；它只证明埋点与候选集合一致。
- 完整环境已安装 cu132 预编译依赖；通过 `PYTHONPATH` 强制导入本项目 worktree 后，
  RTX 5060 + Qwen3-0.6B 上已真实跑通 native / 2q / arc / prefix_cost_2q 四种策略。
- 官方 `test_prefix_caching.py` 中与本项目相关的 10 个 node 已通过；全量 253 项未跑。
- 真实 A/B 的结论是**负/中性**：不做性能提升声明，详见 `docs/06_gpu_experiments.md`。

## 5. 复杂度（结构分析，不是基准测试结论）

| 策略 | hit | free / pin | victim |
| --- | ---: | ---: | ---: |
| LRU | O(1) | O(1) | O(1) |
| 2Q | O(1) | O(1) | O(1) |
| ARC | O(1) | O(1) | O(1)（ghost 有界） |
| PrefixCostAware-2Q | O(1) | O(1) | O(\|Am\|) 重算 + O(log N)（lazy heap） |

PC2Q 的 protected victim 先按当前时钟重算存活条目的衰减分数，再用 `heapq` +
version 懒删除选最小值；`_compact_heap()` 把失效条目控制在有界范围。
hit / free / pin 路径不做任何扫描。
