# 01 · vLLM 0.35.0 源码生命周期分析

状态：**已完成的源码阅读笔记**（不是运行时性能结论）。
基线：`4cc0dd4cb95e7cbe783e2532778520cfda95b914`（vLLM 0.35.0），文件行号均指该提交。

## 1. 关键对象与实际状态

| 对象 | 源码位置 | 本项目关注的状态 |
| --- | --- | --- |
| `KVCacheBlock` | `vllm/v1/core/kv_cache_utils.py:159-214` | `block_id`、`ref_cnt`、`block_hash`、`block_hash_num_tokens`、`prev/next_free_block`（dataclass slots） |
| `FreeKVCacheBlockQueue` | `kv_cache_utils.py:248-` | 用 Block 自身链指针构造双向链表，哨兵头尾；`popleft/remove/append/prepend_n/append_n` 均 O(1)，靠 `num_free_blocks` 维护计数 |
| `BlockHashToBlockMap` | `block_pool.py:38-104` | hash→block_id 的缓存索引；允许同 hash 多 block（`_dup_ids`），不复制 block 对象 |
| `BlockPool` | `block_pool.py:107-` | 分配、命中、释放、淘汰的核心；`free_block_queue` 同时承担“空闲队列”和“原生 LRU 淘汰顺序”两种角色 |
| `SingleTypeKVCacheManager` | `single_type_kv_cache_manager.py` | 真实 prefix lookup 与 `touch/free/cache_full_blocks` 的调用点 |

## 2. 真实调用链（从源码确认）

1. `SingleTypeKVCacheManager` 在首次分配时调用 `block_pool.touch(new_computed_blocks)`
   （`single_type_kv_cache_manager.py:417-419`）。注释明确 coordinator 只对 first-time
   allocation 调用，运行中的请求直接短路 —— 因此 **0.35.0 基线中 touch 已经是“每请求一次”，
   不存在每 decode step 重复计数的现象**。
2. `get_cached_block()`（`block_pool.py:175-201`）按 group 查 `cached_block_hash_to_block`，
   任一 group miss 即返回 None；命中返回 block 列表。
3. `touch()`（`block_pool.py:788-807`）：
   ```python
   if block.ref_cnt == 0:
       self.free_block_queue.remove(block)
   block.ref_cnt += 1
   if self.metrics_collector:
       self.metrics_collector.on_block_accessed(block)
   ```
   **关键点**：只有 `ref_cnt == 0` 时才从 free queue 移除。若请求 A 已持有该 block
   （`ref_cnt > 0`），请求 B 命中同一前缀时不会触发任何“离开候选队列”的动作。
   对原生 LRU 这没有正确性问题（block 本来就不在 free queue 中）；但对可插拔策略，
   这是一次真实复用信号却无法被策略观察到 —— 这正是本项目要修复的语义缺口。
4. `get_new_blocks()`（`block_pool.py:681-722`）从 `free_block_queue.popleft_n()` 取块；
   若取到的是缓存块，先 `_maybe_evict_cached_block()` 删除 hash 索引，再 `ref_cnt = 1`。
   **vLLM 没有单独的 evict 策略调用**：淘汰就是“从 LRU 队首取块并清 hash”。
5. `free_blocks()`（`block_pool.py:812-853`）：`ref_cnt -= 1`；归零后
   - 无 hash / 未开启 caching / `evict_first` → `prepend_n()`（LIFO，优先复用）
   - 有 hash 且 caching 开启 → `append_n()`（FIFO，表现为 LRU）
   - 跨 pool 的 block 递归交给原 pool。
6. `cache_full_blocks()`（`block_pool.py:203-329`）在 block 变满时写入 hash 索引；
   `block_hash_num_tokens` 记录该 hash 覆盖的前缀 token 数，可作为 cost model 的输入。
7. `evict_blocks()`（`block_pool.py:855-873`）由 KV connector 触发，按 block_id 清缓存索引，
   **不释放 block 本身**（`ref_cnt > 0` 时只清 hash）。
8. `reset_prefix_cache()`（`block_pool.py:875-`）要求除 null block 外全部归还，再清空索引。

## 3. 状态图（目标语义，非既成实现）

```
                       ┌────────────────────────┐
   prefix hit ────────▶│ ref_cnt > 0 (active)   │
   (B hits while A     │ 不在 free queue        │
    holds block)       │ policy.on_hit 仍须记录 │
                       └───────┬────────────────┘
                               │ free_blocks(): ref_cnt--
                               ▼
                       ┌────────────────────────┐
                       │ ref_cnt == 0           │
                       │ cached -> candidate    │  ◀── policy.on_free（仅此处可加入候选）
                       └───────┬────────────────┘
                               │ 分配压力
                               ▼
                       policy.evict(n) → victim
                               │
                               ▼
                       清 hash 索引 + 从 free queue 移除
```

## 4. 对本项目的三条设计约束

1. **hit 热度与可淘汰性必须解耦**：`on_hit` 在 `ref_cnt > 0` 时依然更新策略元数据；
   只有 `on_free`（ref_cnt 归零）才把块加入候选结构，`on_pin` 才把它移出。
2. **不能全表扫描**：vLLM 的 hit/free 在请求关键路径上；策略事件必须 O(1) 或 O(log N)。
   `FreeKVCacheBlockQueue` 已用块内链指针做到 O(1) middle removal，策略不应破坏这点。
3. **默认行为兼容**：不开启新策略时必须保持原生 LRU（free queue 顺序）完全一致；
   同名属性如 `free_block_queue.num_free_blocks` 不得改动语义。

## 5. 与相关 PR 的关系（避免把已有工作当原创）

- PR #40270（GPU KV Cache Pluggable Eviction Policy，Open）：提出可插拔 LRU/2Q/ARC，
  且有关于 `ref_cnt > 0` 命中热度更新的讨论。本项目参考其思路，但基于 4cc0dd4 独立实现。
- PR #27539（Frequency- and Cost-Aware Eviction，Closed）：已有 frequency × cost 思路，
  因此本项目不把“频率 × 成本”当作原创点；差异化放在 pinned-hit 正确性、
  scan-resistant admission、前缀位置/链价值建模、可复现 trace 评估。

## 6. 官方源码入口

- https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914
- https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/block_pool.py
- https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/kv_cache_utils.py
- https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/single_type_kv_cache_manager.py
