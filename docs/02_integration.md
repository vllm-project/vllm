# 02 · BlockPool 集成说明

状态：**代码已实现；CPU stub 与真实 vLLM GPU 运行时均已验证，性能结论见 `06_gpu_experiments.md`**。

## 1. 修改清单（相对 4cc0dd4）

| 文件 | 修改 |
| --- | --- |
| `vllm/v1/core/eviction_policy.py` | 新增：纯标准库策略实现（LRU / 2Q / ARC，外加实验性 `PrefixCostAware-2Q` 变体）与工厂 |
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

## 2.1 两种标识：候选集合用 block_id，ghost 用 block_hash

`KVCacheBlock.block_id` 是物理显存槽位编号，会被复用；`block_hash`
（`BlockHashWithGroupId`，哈希字节后附带 KV Cache Group 后缀）才是内容标识。
两者的分工必须严格：

| 结构 | 键 | 原因 |
| --- | --- | --- |
| `a1in` / `am` / `t1` / `t2` / lazy heap / reuse 计数 | `block_id` | 描述“某个槽位当前驻留什么”，只在驻留期间有意义 |
| `a1out` / `b1` / `b2` ghost 历史 | `block_hash` | 描述“这段内容最近被淘汰过”，必须跨越槽位复用 |

早期实现把 ghost 也按 `block_id` 索引，产生两类错误（已修复，回归测试见
`tests/kv_cache_opt/test_ghost_logical_identity.py`）：

- **误判**：槽位 7 原存 Prefix A，淘汰进 `a1out` 后被重新分配给 Prefix B；
  B 释放时看到 `block_id == 7` 命中 ghost，把 B 当成 A 的复用而提升到 protected。
- **漏判**：Prefix A 淘汰后由另一个槽位重新缓存，`block_id` 变了，ghost 记录
  永远命中不了，真实的跨槽位复用信号丢失。

`BlockPool` 传给策略的 `block_hash` 已经是 `BlockHashWithGroupId`，因此 Group
标识天然包含在 ghost 键里；无 hash 的块（未进前缀缓存）不写 ghost、也不匹配 ghost。

## 3. 启用方式

```bash
# 方式 A：环境变量（无需改动 VllmConfig）
export VLLM_KV_EVICTION_POLICY=prefix_cost_2q

# 方式 B：代码构造
pool = BlockPool(..., eviction_policy="2q",
                 eviction_policy_kwargs={"ghost_multiplier": 2})
```

可用名称：`lru`、`2q`、`arc`、`prefix_cost_2q` / `pc2q`（实验性变体）；
`none` / `native` / `native_lru` 或空值表示关闭（默认）。

**配置层边界（封版事实）**：两个入口都由 `BlockPool` 自己解释——构造参数
`eviction_policy`，或 `__init__` 里读取的 `VLLM_KV_EVICTION_POLICY`。`KVCacheCoordinator`
只是把参数透传下去。`CacheConfig`、`EngineArgs`、CLI 都没有对应字段，因此
`vllm serve --kv-eviction-policy=2q` **不成立**。接入方式登记在
`docs/05_status_and_resume.md` 的 Future Work 第 1 条。

## 3.1 热路径：O(1) 候选判断而不是复制集合

`BlockPool._take_free_blocks` 每次分配都要判断“队首这个块是不是可淘汰候选”。
最初写成 `head.block_id not in policy.candidates()`，而 `candidates()` 的实现是
`set(a1in) | set(am)`——等于每次分配都复制一遍候选集合。CPU 微基准实测：
2048 个候选时 **33–36 µs/次**，8192 个时 **143–146 µs/次**。

现在热路径调用 `EvictionPolicy.is_candidate(block_id)`：LRU / 2Q / ARC / PC2Q 都是
一次 dict/set 成员判断，实测 **0.068–0.178 µs/次**，与候选规模无关。
`candidates()` 保留给 `validate()`、`stats()` 和测试做参考实现。

等价性由 `tests/kv_cache_opt/test_candidate_membership.py` 固定：固定种子的随机
on_free / on_hit / on_pin / evict 事件流，每步断言 `{bid | is_candidate(bid)}` 与
`candidates()` 完全相等；另有未覆写该方法的第三方策略走默认回退的一致性测试。

## 4. 验证方式与边界

- `tests/kv_cache_opt/test_blockpool_integration.py`：注入最小依赖 stub 后
  **加载真实的修改版 `block_pool.py`**，验证默认 LRU 顺序、四种策略下
  free queue 与策略候选集合一致、pinned 双请求命中、request_id 去重、
  reset 清空。共 14 项集成测试通过。
- 自研测试合计 90 项：策略语义 37、模拟器生命周期 23、BlockPool 集成 14、
  ghost 逻辑标识回归 8、候选成员等价性 8。
- 该 stub 测试使用的是简化的 free-queue，**不等价于 vLLM 官方
  `test_prefix_caching.py`**；它只证明埋点与候选集合一致。
- 完整环境已安装 cu132 预编译依赖；通过 `PYTHONPATH` 强制导入本项目 worktree 后，
  RTX 5060 + Qwen3-0.6B 上已真实跑通 native / 2q / arc / prefix_cost_2q 四种策略。
- 官方 `test_prefix_caching.py` 中与本项目相关的 10 个 node（8 个 node id）已通过；
  该文件**全量 253 项未跑完**：尝试运行后前 15 项通过，随后依赖 `facebook/opt-125m`
  权重的用例在离线 WSL 环境 DNS 解析失败（`[Errno -3] Temporary failure in name
  resolution`），每个用例重试约 100 s，证据见
  `results/tests_prefix_official_network_blocked.log`。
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
