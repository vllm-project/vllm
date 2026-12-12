# 03 · 淘汰策略设计与对比

状态：**设计说明 + 已实现代码**。复杂度为结构分析；性能数字只来自
`docs/04_experiments.md` 的 CPU 模拟，不代表 vLLM 运行时收益。

## 1. 四条策略的对照

| 策略 | 核心结构 | 准入 | 提升/适应 | victim | 复杂度 | 本项目状态 |
| --- | --- | --- | --- | --- | --- | --- |
| LRU |哈希表 + OrderedDict | 所有空闲缓存块 | hit 移到 MRU | 队首最旧 | O(1) | 已实现，含 pinned-hit 记录 |
| 2Q |A1in FIFO / Am LRU / A1out ghost | 新块进 probationary | 再次真实命中或 ghost 命中进 protected | 先 A1in，再 Am | O(1)，ghost 有界 | 已实现 |
| ARC |T1 / T2 + B1 / B2 ghost + 参数 p | 新块进 T1 | ghost 命中调整 p，在 recency/frequency 间自适应 | 按 p 在 T1/T2 间选 | O(1)，ghost 有界 | 已实现 |
| PrefixCostAware-2Q |2Q 分层 + cost score + lazy heap | 新块进 probationary（scan-resistant） | 真实跨请求命中进 protected，按 score 排序 | probationary 先出；protected 取最低 score | hit/free O(1)，protected victim O(|Am|)+O(log N) | 已实现，工作名 |

## 2. 为什么要有 pinned-hit 信号

在基线 `BlockPool.touch()` 中，只有 `ref_cnt == 0` 才操作 free queue。
当请求 A 持有共享前缀、请求 B 命中同一前缀时：`ref_cnt` 从 1 变 2，
但没有任何“块被访问”的信号进入淘汰逻辑。对原生 LRU 无害（块本来不在队列里），
但任何基于频率/价值的策略都会漏掉这次真实复用。

本项目的修正是把两个维度拆开：

```
hit 信号  -> policy.on_hit()   无条件触发（pinned 也算）
可淘汰性  -> policy.on_free()  仅 ref_cnt 归零时触发
          -> policy.on_pin()   离开候选集合时触发
```

并用 `request_id` 去重，避免同一请求在 decode 阶段的重复 lookup 被当成多次复用。
注意：0.35.0 中 `touch()` 实际只在首次分配时调用，本来就不是每 step 一次；
去重是给策略层的防御性设计，不是修复一个已经存在的 decode 重复计数 bug。

## 3. PrefixCostAware-2Q 的 score

```
score = token_cost × (1 + α × chain_bonus) × (1 + reuse_count)
chain_bonus = (chain_length − prefix_position) / chain_length
```

- `token_cost`：该块对应的预计 Prefill token 数（由 `block_size` / `block_hash_num_tokens` 估计）。
- `chain_bonus`：越靠近前缀链头部，丢失后对后续命中长度的破坏越大，因此保留价值更高。
- `reuse_count`：按 request_id 去重后的真实跨请求复用次数。
- 衰减：`score × (1 − decay)^age`，在 victim 选择时惰性计算，避免每次 hit 遍历全池。

**这是可解释的启发式模型，不是理论最优解，也不是已验证的端到端收益。**

## 4. 复杂度声明的边界

- LRU / 2Q / ARC 的 hit、free、pin、victim 均为 O(1)（ARC ghost 有界）。
- PC2Q 的 protected victim 先对存活的 protected 条目做 O(|Am|) 衰减重算，
  再用 `heapq`（O(log N)）+ version 懒删除取最小；lazy heap 在
  `_compact_heap()` 中保持有界。**不宣称 O(1) amortized。**
- hit / free / pin 路径不做扫描；`_policy_access()` 只读取块已有字段与 O(1) 元数据字典。

## 4.1 Ghost 历史的标识：必须用内容 hash，不能用电槽 id

2Q 的 `A1out` 与 ARC 的 `B1` / `B2` 都表示“这段*内容*刚被淘汰过”。
如果用 `block_id` 做键，语义就退化成“这个*槽位*刚被淘汰过”，会同时产生误判与漏判：

| 场景 | 用 `block_id` 的结果 | 用 `block_hash` 的结果 |
| --- | --- | --- |
| 槽位 7 存 A 被淘汰，槽位 7 重新装入 B 并释放 | B 被误判为 A 的 ghost hit，直接进 protected（一次扫描就能骗过 scan-resistant 准入） | B 作为新内容进 probationary，A 的 ghost 记录保留 |
| A 被淘汰后，由槽位 11 重新缓存 A | 键从 7 变 11，ghost 永远命中不了，复用信号丢失 | 键仍是 A 的 hash，命中并提升 |

因此本项目的键划分是：**候选/驻留结构用 `block_id`，ghost/历史结构用
`block_hash`**。`vLLM` 的 `block_hash` 是 `BlockHashWithGroupId`，Group 后缀
天然进入键，所以同一 token 前缀在不同 KV Cache Group 下不会互相冒充。
无 hash 的块不参与 ghost（它们本来就不在前缀缓存里）。

这条修复改变了模拟器与真实 GPU 的实验数值：修复前 ghost 命中既会误触发、
也会漏触发，等于给 2Q/ARC/PC2Q 的准入逻辑加了随机噪声；当前所有实验数据
都是修复后重跑的（旧的修复前数据归档在
`benchmarks/kv_cache_eviction/results/archive_pre_ghost_fix/`，不可引用）。

## 5. 与已有工作的差异（避免误称原创）

- PR #40270 已提出 GPU KV Cache 可插拔 LRU/2Q/ARC，并有 `ref_cnt > 0` 命中讨论。
  本项目是**基于 4cc0dd4 的独立实现 + 针对该语义的回归测试**，不是原创可插拔框架。
- PR #27539 已有 Frequency- and Cost-Aware Eviction。
  本项目**不把“频率 × 成本”当原创点**，差异化只放在：
  pinned-hit 正确性的显式测试、ghost 历史的逻辑标识与对应回归测试、
  scan-resistant admission、前缀位置/链价值建模、
  可复现 workload trace 与同容量对照方法。
- `PrefixCostAware-2Q` 的定位是**实验性变体**：它的评分用
  `reuse × chain_value × decay` 与 `token_cost` 组合，公式与 PR #27539 的
  `FrequencyCostEvictionPolicy` 并不等同，不构成对该 PR 的复现。实测中它与普通 2Q
  基本并列（0.4500 vs 0.4501），因此只在文档里作为对照分支存在，不作为卖点。
- 没有上游合并，不能写“贡献给 vLLM 官方主线”；只能写“基于 vLLM 二次开发”。
