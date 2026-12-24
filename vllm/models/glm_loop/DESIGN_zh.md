# GLM-5.4 在 vLLM 中的实现说明（对比用）

> 本文给人看，用来和 **vLLM 原有 DSA forward** 以及 **SGLang 的 LoopLM 实现**做对比。
> 对应代码：`vllm/models/glm_loop/{common/layout.py, nvidia/model.py, nvidia/attention.py, common/multimodal.py}`，
> 外加 `flashmla_sparse.py` 里新增的 `SparseMLABank` / `prepare_sparse_bank` /
> `forward_sparse_bank`（纯加法扩展点，见 4.7）。
> DSA attention 增加 `_get_rope_inputs` 扩展点，供 GLM-5.4 的 MRoPE 路径复用已有融合内核。
>
> 现状：K=1 和 K≥2 都已实现，BF16 和 fp8 KV cache 都支持，backend 要求 FlashMLA sparse。

---

## 0. 一句话总结

- **模型类**：`GlmLoopForCausalLM` 继承 `GlmMoeDsaForCausalLM`（CUDA 上即
  `DeepseekV32ForCausalLM`）。GLM-5.4 checkpoint 使用 `GlmLoopDecoderLayer`，
  复用 DSA 层的 forward 和 GlmMoeDsa 使用的 DeepseekV2 MLP/MoE，使用普通 SwiGLU。
- **构建期**：层表从 `P+L+C` 个物理层展开成 `P+K·L+C` 个 slot。后续 cycle 的 slot **复用 cycle 0 的模块对象**，
  只保留自己的 MLA attention 层（所以 KV cache 是独立的）。Top-K 的复用关系也在构建期通过 index group 接好。
- **forward**：仍然是逐 slot 线性执行。唯一的新增是进入**区域边界**时调用 `_enter_region`：
  把残差流还原成真实值，再做 cycle 之间的 damp 混合。forward 里**没有任何 Top-K 相关代码**。

---

## GLM5Next 多模态继承关系

```text
Glm4vForConditionalGeneration
  └─ Glm5NextForConditionalGenerationBase   # 共用 ViT、processor 和图文 embedding
       ├─ Glm5NextForConditionalGeneration  # HasInnerState / IsHybrid，使用 KDA
       └─ GlmLoopForConditionalGeneration  # 无 KDA / KPool / mHC
            └─ language_model: GlmLoopForCausalLM
```

`GlmLoopForConditionalGeneration` 只选择语言模型和 checkpoint 前缀映射，
ViT 构造及执行直接继承 GLM5Next 共用基类。不能继承带 KDA 标记的最终类后保留
`is_hybrid=True`，否则框架会建立不属于这个 checkpoint 的状态缓存。

GLM-5.4 的语言模型、专家、MTP、ViT block MLP 和 patch merger 都使用普通 SwiGLU。
ViT 构造时传入 `use_swiglu_clamp=False`，不读取文本或视觉配置的截断阈值。
ViT block 的 norm epsilon 读取 `vision_config.rms_norm_eps`。

循环执行相关字段在 `GlmLoopTextConfig` 中。配置展开在量化配置创建前完成，
同时展开外层 `quantization_config` 的物理层排除项；`indexer_types` 以 checkpoint
为准。78 个物理层（26 + 28 + 24）展开为 106 个执行层（26 + 2 × 28 + 24）。

`position_embedding_type=mrope-interleave` 使用 GLM 的 T/H/W 交错轴映射。
轴映射由公共 RoPE 层的 `build_glm_mrope_axis_map` 构建；GLM-5.4 的注意力层
仅保存映射，并将三轴 cos/sin cache 适配为 DSA 融合 kernel 的逐 token cache。
旋转位置和因果窗口位置必须分开：前者来自 MRoPE，后者根据请求的 `seq_lens`、
`query_start_loc` 和 `req_id_per_token` 恢复连续 token 序号。

实际启动方式和限制见 [GLM-5.4 文档](../../../docs/models/glm_loop.md)。

后续 cycle 的主 KV 使用 `MLAAttentionSpec` 与 `SlidingWindowManager`，通过现有 hybrid manager
回收窗口前的 block。prefill 保留首个 query 所需的 W−1 历史以及整个在途
chunk；FP8 转 BF16 gather 使用 `seq_starts` 裁剪，workspace 索引相应减去
裁剪起点。prefix 和 current 分别使用 cycle 0 与 SWA 的 metadata/block table。
`loop_kv_cache_swa=false` 可用于与原有全量 KV 做精度对照。
两个 KV 策略开关均通过引擎 `additional_config` 传入，不写入 checkpoint
的 HF 模型配置。未传入时，SWA 回收开启，TP 层分片关闭。

`loop_kv_cache_layer_sharding=true` 将主 MLA KV 按有效层序号在 TP 组内持有，
indexer K 仍复制。容量规划只分配最多的本地层以及完整计入的双 current/
双 prefix 预取缓冲区。纯 decode 步只传每个 token 的 sparse attention 实际读取的行
（top-k，later cycle 再加窗口）：owner 把这些行 gather 进连续暂存区，在 compute stream
上 broadcast，其余 rank 用重映射后的行号直接读暂存区；传输量与上下文长度无关，
也没有 host 同步。含 prefill 的步仍由独立 NCCL communicator 按 prefix/current 的确定顺序
传输当前 batch 的有效物理 page 区间，保持原 block 编号。融合 FP8 路径在
当前层 MLA 计算期间预取下一层旧 KV，在输出投影与 MoE 的后续 TP collective 前等待预取完成；
普通 forward 路径在进入 attention 前完成预取，
避免不同 rank 的 allocator 同步与跨 communicator 通信形成等待环。
每层写入的当步 MLA latent 在所有 TP rank 上一致，
只有 owner 跨步持久保留。prefix ring 与 current ring 分离，避免源层的
current scratch 被其他层复用后影响后续 cycle。该选项目前要求 eager、TP≥2，
不支持 KV transfer/offloading 或 MTP；不涉及 zops。

---

## 图解

下面的图都按 **P=2, L=4, K=2, C=1，IndexShare4** 来画（共 11 个 slot），K=2 比正文例子的 K=3 更紧凑。
K=3 时，图里 cycle 1 的部分会再重复一次。框内只写英文和代码名，中文说明放在行尾或图下方。

### 图 1：forward 总览（原版 vs GLM-5.4）

```text
   DeepseekV32Model.forward              GlmLoopModel.forward  (K=2)
   ────────────────────────              ─────────────────────────────

        embed                                 embed
          │                                     │
          ▼                                     ▼
   ┌──────────────┐                     ┌────────────────┐
   │ layer 0      │                     │ slot 0, 1      │  prelude
   │ layer 1      │                     └───────┬────────┘
   │ layer 2      │                             ◆  enter cycle 0  : 还原残差, 存 x0, 算 β0
   │   ...        │                     ┌───────▼────────┐
   │ layer N-1    │                     │ slot 2..5      │  cycle 0  = 物理层 2..5
   └──────┬───────┘                     └───────┬────────┘
          │                                     ◆  enter cycle 1  : 还原残差, x1 = mix(x0, z0, β0), 算 β1
          │                             ┌───────▼────────┐
          │                             │ slot 6..9      │  cycle 1  = 物理层 2..5 的权重, 自己的 KV
          │                             └───────┬────────┘
          │                                     ◆  enter coda     : 还原残差, x2 = mix(x1, z1, β1)
          │                             ┌───────▼────────┐
          │                             │ slot 10        │  coda     = 物理层 6
          │                             └───────┬────────┘
          ▼                                     ▼
      final norm                            final norm
```

- 两边每一层的调用方式完全一样：`layer(positions, h, residual, attn_in)`。
- GLM-5.4 只多了 `◆`（`_enter_region`），而且只出现在区域边界上。
- `z_k` 是第 k 个 cycle 的原始输出，`x_k` 是第 k 个 cycle 的输入，`mix` 是 damp 混合（见图 4）。

### 图 2：构建期，后续 cycle 的 slot 和 cycle 0 共享什么

```text
      cycle 0 slot s  (s = 2..5)                      cycle 1 slot s+L  (6..9)
      DeepseekV32DecoderLayer                         GlmLoopLaterCycleDecoderLayer
                                                      self_attn = GlmLoopLaterCycleAttention

      input_layernorm           ═══════ shared ═════▶ input_layernorm
      self_attn                                       self_attn
        fused_qkv_a_proj        ═══════ shared ═════▶   fused_qkv_a_proj
        q_a_layernorm           ═══════ shared ═════▶   q_a_layernorm
        q_b_proj                ═══════ shared ═════▶   q_b_proj
        kv_a_layernorm          ═══════ shared ═════▶   kv_a_layernorm
        kv_b_proj               ═══════ shared ═════▶   kv_b_proj   (+ impl.kv_b_proj)
        o_proj                  ═══════ shared ═════▶   o_proj
        indexer   (F slot only)                         (none)
        MLA layer itself        ─────── own ────────    MLA layer itself
          layer_name  layers.s.self_attn.attn             layer_name  layers.(s+L).self_attn.attn
          KV cache    #s                                  KV cache    #(s+L)
          W_UK_T / W_UV                                   W_UK_T / W_UV  (算自共享的 kv_b_proj)
      post_attention_layernorm  ═══════ shared ═════▶ post_attention_layernorm
      mlp  (DeepseekV2MoE)      ═══════ shared ═════▶ mlp  (DeepseekV2MoE)
```

- `shared` 表示**同一个 Python 模块对象**，所以 `named_modules()` 和 `named_parameters()` 只会看到一份。
  权重加载、量化后处理都只跑一次，cycle 1 的 slot 也不会出现在 checkpoint 名字里。
- `own` 表示每个 slot 各自独立：MLA attention 层本身、它的 `layer_name` 和 KV cache。
  所以 cycle 0 和 cycle 1 各有一份 KV。
- cycle 1 的 slot 只构建自己的 MLA attention 层，norm 和 MoE 直接引用左边的对象，不会先分配再丢掉。
  MLA 的几个投影在 attention 构建时会创建一次，随后在 `share_glm_loop_source` 里被换成左边的对象；它们都是普通 Linear，不会注册到 forward context。

### 图 3：构建期，Top-K 的 index group 归属

```text
 region          prelude  │        cycle 0         │        cycle 1         │ coda
 slot             0    1  │   2    3    4    5     │   6    7    8    9     │  10
 F/S              F    F  │   F    S    S    S     │   S    S    S    S     │   F
                  │    │  │   │    │    │    │     │   │    │    │    │     │   │
 index group     G0   G1  │  G2 ◀──┴────┴────┘     │  G2   G2   G2   G2     │  G3
                          │   │                    │   ▲    ▲    ▲    ▲     │
                          │   └─ writes buf2 ──────┼───┴────┴────┴────┘     │
 logical buffer  shared   │  buf2                  │  buf2  (read only)     │  shared
```

- F 表示该层运行 indexer、写 Top-K；S 表示该层挂到某个 group 上，读那个 group 的 Top-K。
- 原版 builder 的规则：遇到 F 新建 group；遇到 S 挂到 `current_group`，也就是最近一个 F。
- GLM-5.4 在建 slot 6..9 之前，把 `current_group` 强制设为配对 cycle 0 slot 的 group，这里都是 G2。
  所以 forward 时 slot 6..9 读到的就是 slot 2 本轮算出来的 Top-K，forward 代码里不用传任何东西。
- cycle 0 的 anchor（slot 2）写**独占的 buf2**。freq=1 时 cycle 0 每层都是 anchor，各有一块 buffer，互不覆盖。
- 进入 coda 时，`current_group` 恢复为 cycle 0 结尾时的 group，coda 自己的 F（slot 10）再新建 G3。
- slot 2 是被复用的 anchor，所以它会关闭「短 prefill 跳过 indexer 打分」，保证一定写出 Top-K。K=1 时没有被复用的 anchor，行为和原版一致。

### 图 4：区域边界 `_enter_region` 的数据流

```text
   previous layer output
     h = 本 rank 的 MoE 部分和 (还没 all-reduce)
     r = residual
          │
          ▼
   x = all_reduce(h) + r                         ① 还原真实残差流
          │
          ├─ enter cycle 0 :  β0 = σ(gate0(rmsnorm(x)))                    ② 只算 β，不混合
          │
          ├─ enter cycle k :  x  = x_{k-1} + β_{k-1} · (x − x_{k-1})       ② 混合上一个 cycle
          │                   βk = σ(gatek(rmsnorm(x)))
          │
          └─ enter coda    :  x  = x_{K-1} + β_{K-1} · (x − x_{K-1})       ② 最后一次混合
          │
          ▼
   cycle_input = x ;  h = x.clone()              ③ damp 时另存 x_k
          │
          ▼
   next layer:  layer(positions, h, residual=None, ...)
                └─ residual 为 None 时走「首层」分支：residual = h，h = input_layernorm(h)
```

- K≥2 固定使用归一化 gate 的 damp 混合；K=1 不混合。
- 第 ③ 步要 clone：下一层会把输入当作 residual，还可能原地更新它，但混合时需要原始的 `x_k`。

### 图 5：cycle 1 的双 bank 注意力（`GlmLoopLaterCycleAttention`）

```text
            q = concat(ql_nope, q_pe)          (ql_nope 已吸收 W_UK_T，两边共用)
                         │
          ┌──────────────┴───────────────┐
          ▼                              ▼
   ┌───────────────────────┐      ┌────────────────────────────┐
   │ prefix bank           │      │ window bank                │
   │ KV  = source slot s   │      │ KV  = this slot s+L        │
   │ idx = cycle-0 Top-K   │      │ idx = [pos-W+1 .. pos]     │
   │       (2048, from G2) │      │       W = loop_swa_window  │
   │ _forward_bf16_kv      │      │ triton_convert_req_index_  │
   │                       │      │ + _bf16_flash_mla_kernel   │
   └───────────┬───────────┘      └─────────────┬──────────────┘
               │ out_a, lse_a                   │ out_b, lse_b
               └───────────────┬────────────────┘
                               ▼
                  merge_attn_states(out_a, lse_a, out_b, lse_b)
                               │      = 在 (A ∪ B) 上做一次 softmax，重叠 token 算两次
                               ▼
                    bmm(attn_out, W_UV)  →  output
```

- 两个 bank 都在 latent 空间（`kv_lora_rank` 维）计算，合并之后才乘一次 `W_UV`。
- window bank 自己做索引转换：group 内的非 anchor 层会被 group 直接返回缓存的 cycle 0 索引。

### 图 6：两组 KV 在 token 维度上各读哪些位置

```text
 token position   0   1   2   3   ...                 t-W+1  ...  t-1   t
                  ─────────────────────────────────────────────────────────
 KV of slot s     ■   ■   ■   ■   ...  ■   ■   ■   ■   ■      ...  ■     ■     cycle 0 写入
   prefix bank        ▲       ▲        ▲       ▲           ▲            ▲      读 Top-K 选中的 2048 个

 KV of slot s+L   ■   ■   ■   ■   ...  ■   ■   ■   ■   ■      ...  ■     ■     cycle 1 写入
   window bank                                         ▲  ▲  ▲  ▲ ... ▲     ▲      只读最近 W 个
```

- 两组 KV 都按全量存，每个 token 都有。
- cycle 1 的 KV 实际只会读最近 W 个位置，这就是第 6 节「后续 cycle 的 KV 显存」那条可以优化的地方。

---

## 1. 术语和例子

| 符号 | 含义 | config 字段 |
| --- | --- | --- |
| P | prelude 层数 | `loop_prelude_layers` |
| L | 循环块层数 | `loop_layers` |
| K | 循环次数 | `loop_cycles` |
| C | coda 层数 | `loop_coda_layers` |

下文统一用这个例子：**P=2, L=4, K=3, C=1，IndexShare4**（`index_topk_freq=4, index_skip_topk_offset=3`）。

- 物理层：`2 + 4 + 1 = 7` 层（checkpoint 里是 layer 0..6）
- 执行 slot：`2 + 3×4 + 1 = 15` 个（slot 0..14）

```text
slot:      0  1 | 2  3  4  5 | 6  7  8  9 | 10 11 12 13 | 14
区域:   prelude |  cycle 0   |  cycle 1   |   cycle 2   | coda
物理层:    0  1 | 2  3  4  5 | 2  3  4  5 |  2  3  4  5 |  6
F/S:       F  F | F  S  S  S | S  S  S  S |  S  S  S  S |  F
                ◆            ◆            ◆             ◆      ← region_boundaries = (2, 6, 10, 14)
```

- F 表示该层自己运行 indexer、算 Top-K；S 表示复用别人的 Top-K。
- 物理层上的 F/S 按训练时的 anchor 规则得到：`max(id-3+1, 0) % 4 == 0` 时为 F。
- 后续 cycle 一律是 S，复用 cycle 0 **相同 offset** 的那个 slot 的 Top-K。
- coda 保留它对应物理层（layer 6）的 F/S。

这个 pattern 由 `expand_glm_loop_config()` 从配置中的 `indexer_types` 展开，写入 `config.index_topk_pattern`。
`DeepseekV32Attention` 本来就会读这个字段来决定是否创建 indexer，所以 attention 代码不用改。

---

## 2. config 阶段（模型构建之前）

checkpoint 的 `architectures` 直接选择 GLM-5.4 的实现类：
`MODELS_CONFIG_MAP["GlmLoopForConditionalGeneration"]` →
`GlmLoopForCausalLMConfig`。不再依赖 `use_loop` 开关。

1. `verify_and_update_model_config` 在创建量化配置前展开物理层布局和量化排除项。
   `expand_glm_loop_config` 可以重复调用，记录物理层数并派生实际执行层数和 Top-K 模式。
2. `verify_and_update_config` 校验部署选项和窗口大小，读取已经展开的循环执行布局。
   K≥2 要求 `FLASHMLA_SPARSE` 和 128 的整数倍窗口。B200 自动选择 `fp8_ds_mla`；BF16 也支持。
3. 支持 checkpoint 的 MTP 层及 PCP/DCP；SP-MoE、DBO、EPLB、HiSparse、非 CUDA
   平台以及其它投机解码方法仍不支持。

MLA、DSA、indexer LayerNorm、循环执行、归一化 damp gate 和重叠双 KV bank 都是固定结构，
不再保存对应的布尔开关。视觉配置直接使用 GLM5Next 的格式，输出宽度保持与 GLM-5.4 的文本模型一致。

---

## 3. 构建阶段（`__init__`）

### 3.1 原版 vLLM

```python
# DeepseekV32Model.__init__（原版，未修改）
self.topk_indices_buffer = torch.empty(
    max_num_batched_tokens, index_topk
)  # 全模型只有一块
index_group_builder = SparseMLAIndexGroupBuilder(self.topk_indices_buffer, ...)
self.layers = make_layers(
    N,
    lambda prefix: DeepseekV32DecoderLayer(
        ..., index_group_builder=index_group_builder
    ),
)
```

建层逻辑写在 `__init__` 内部的 lambda 里，没有可以覆盖的扩展点。所以 `GlmLoopModel.__init__` **不调用父类的 `__init__`**，
而是按原样重建同样的属性（embedding、Top-K buffer、index group builder、norm 等），只把这个 lambda 换成 `_GlmLoopSlotBuilder.build`。
PP 和 SP 在 config 阶段就被拒绝了，所以子类里省掉了 `PPMissingLayer` 相关的分支。
`load_weights`、`embed_input_ids` 直接继承父类。

`SparseMLAIndexGroupBuilder` 的规则（`index_group.py:359`）：

- 遇到 F 层（有 indexer）就**新建一个 group**，group 里有独立的 `physical_topk_indices` 工作区；
- 遇到 S 层就**挂到 `current_group`**，也就是最近一个 F 层的 group；
- 每次 forward，group 内第 0 个层负责把 logical Top-K 转成 physical 索引，其余层等待 event 后直接复用。

也就是说，原版的 Top-K 复用本来就是「构建期确定归属，运行期按 group 共享」。

### 3.2 GLM-5.4：`_GlmLoopSlotBuilder.build()` 按 slot 控制归属

`make_layers` 按 slot 顺序逐个调用 `_GlmLoopSlotBuilder.build`，它在每个 slot 构建前改两样东西：
`index_group_builder.current_group` 和传给该层的 logical Top-K buffer。

用上面的例子逐个 slot 看：

| slot | 区域 | F/S | 挂到的 group | logical buffer | 额外动作 |
| --- | --- | --- | --- | --- | --- |
| 0 | prelude | F | 新建 G0 | shared | |
| 1 | prelude | F | 新建 G1 | shared | |
| 2 | cycle 0 | F | 新建 G2 | **独立 buf2** | 记录 sources[2], slot_groups[2]=(G2,buf2) |
| 3 | cycle 0 | S | G2 | buf2 | 记录 sources[3] … |
| 4 | cycle 0 | S | G2 | buf2 | |
| 5 | cycle 0 | S | G2 | buf2 | |
| 6 | cycle 1 | S | **强制设为 slot 2 的 G2** | buf2 | 共享 slot 2 的模块 |
| 7 | cycle 1 | S | 强制 G2（slot 3 的 group） | buf2 | 共享 slot 3 的模块 |
| … | … | … | … | … | |
| 13 | cycle 2 | S | 强制 G2 | buf2 | 共享 slot 5 的模块 |
| 14 | coda | F | 先恢复为 cycle 0 末尾的 group，再因为是 F 新建 G3 | shared | |

几个要点：

- **为什么 cycle 0 的 anchor 要独立 buffer**：freq=1 时 cycle 0 的每层都是 F，都会写 logical buffer。
  如果共用一块，offset 1 会覆盖 offset 0 的结果，cycle 1 的 offset 0 读到的就是错的。
  decode 阶段 group 的 physical 工作区本身是独立的，但大 prefill（token 数超过工作区行数）会从 logical buffer 重新转换，
  所以 logical buffer 也必须独立。代价是每个 anchor 多一块 `[max_num_batched_tokens, 2048] int32`。
- **为什么进入 coda 要恢复 group**：SGLang 的语义是「后续 cycle 不推进相邻链」。
  如果 coda 第一层是 S，它应该接 cycle 0 最后那个 anchor 的 Top-K，而不是 cycle 2 的。
- 对应 SGLang 运行期的 `cycle0_topk[offset]`、`adjacent_topk`、`topk_sources/last_uses` 这些逻辑，
  vLLM 这边在构建期就全部确定了。

### 3.3 GLM-5.4：后续 cycle 的 slot 如何共享权重

后续 cycle 的 slot 是 `GlmLoopLaterCycleDecoderLayer`（继承 `DeepseekV32DecoderLayer`）。它不调用父类的 `__init__`，否则会多分配一整层 MoE。
它只构建自己的 `GlmLoopLaterCycleAttention`，然后直接引用 src 的**同一个对象**：

```text
DecoderLayer:  input_layernorm, post_attention_layernorm, mlp(整个 MoE)      ← 构造时直接引用
self_attn:     fused_qkv_a_proj, q_a_layernorm, q_b_proj, kv_a_layernorm, kv_b_proj, o_proj
               以及 self_attn.impl.kv_b_proj（MLAAttention 构建时把 kv_b_proj 交给了 impl）
                                                                          ← share_glm_loop_source() 里替换
```

forward 直接用父类 `DeepseekV32DecoderLayer.forward`，没有重写。

**保留为 slot 自有的**：`self_attn` 这个 MLAAttention 本身，包括它的 `layer_name`、KV cache、`_k_scale`、
index group 注册，以及 rotary cache。

**和 SGLang 的对比**：

| | SGLang | vLLM（本实现） |
| --- | --- | --- |
| 共享粒度 | Parameter（`setattr` 每个 `nn.Parameter`） | 子模块对象 |
| 量化后处理 | 需要 `iter_glm_loop_quantization_modules` 跳过别名层，再用 `sync_glm_loop_quantized_parameters` 回填 | 不需要处理：`named_modules()` 自动去重，每个物理层只处理一次 |
| MoE router bias 引用 | 需要 `sync_glm_loop_moe_correction_bias` 修正 | 不需要：整个 MoE 是同一个对象 |
| MLA 派生张量 `w_kc/w_vc` | 需要 `sync_glm_loop_mla_derived_tensors` 拷贝 | 每个 slot 的 attention 自己从共享的 `kv_b_proj` 计算 `W_UK_T/W_UV`（多一点显存，换来不用写同步代码） |

### 3.4 其他构建期改动

- 「短 prefill 走 dense MHA、跳过 indexer 打分」这条路径，只对**被后续 cycle 复用 Top-K 的 anchor** 关闭
  （`_dense_mha_metadata_layer_name = ""`），保证这些 anchor 一定写出 Top-K。
  builder 在构建后续 cycle 的 slot 时记录它挂到的 group 的 anchor（`reused_anchors`）。
  K=1 时没有复用，所以完全保持原版 DSA 的行为，不会拖慢短 prefill。
  对应 SGLang 的 `loop_force_mla`；SGLang 关闭的范围更大（loop 层全关，IndexShare4 时所有层都关）。
- 后续 cycle 的 attention 在 `share_glm_loop_source(source_attn, loop_swa_window)` 里换入共享的投影，
  并记录源层的 `layer_name` 和窗口偏移。
- 始终使用 `model.loop_damp_gates = ModuleList(K × Linear(hidden, 1))`；K 至少为 2，加载时要求每个 gate 的 weight 和 bias 完整，直接使用训练权重。
- `set_moe_parameters` 按对象 id 去重，`num_moe_layers` 按物理层计数。

---

## 4. forward 的变化（重点）

### 4.1 先理解 vLLM 层间的残差约定

vLLM DSA 的 decoder layer 输入输出是一对 `(hidden_states, residual)`，但 **`hidden_states` 并不是已经归约好的值**：

```text
layer i 输出:  hidden_states = MoE/MLP 的「本 rank 局部和」（reduce_results=False，还没 all-reduce）
               residual      = 截至 attention 之后的残差

layer i+1 开头: fused_allreduce_rms_norm(hidden_states, residual, input_layernorm)
               = norm( all_reduce(hidden_states) + residual )   ← all-reduce 被融合进下一层的 norm
```

所以任意两层之间，**真实的残差流**是：

```text
x = all_reduce(hidden_states) + residual
```

区域边界要对 x 做 damp 混合，必须先把它算出来。这就是 `_enter_region` 第一步做的事。
SGLang 对应 `materialize_glm_loop_residual`。SGLang 那边 hidden 已经归约过，只需要 `h + r`；
它通过拒绝 `--enable-flashinfer-allreduce-fusion` 来避免同样的问题。vLLM 的 DSA 默认就是融合的，所以这里显式补一次 all-reduce。

还原之后返回 `residual=None`。下一层看到 `residual is None` 时会走「首层」分支：
`residual = hidden_states; hidden_states = input_layernorm(hidden_states)`，语义正好吻合。

### 4.2 原版 `DeepseekV32Model.forward`（简化）

```python
hidden_states, attn_in = embed(...)          # 可能用 fused_embed_norm 同时算好第一层的 norm
residual = None
[SP 切分]
for idx, layer in enumerate(self.layers[start:end]):
    [aux hidden states 收集]
    hidden_states, residual = layer(positions, hidden_states, residual, attn_in)
    attn_in = None
[PP: 非最后一个 rank 直接返回 IntermediateTensors]
hidden_states, _ = fused_allreduce_rms_norm(hidden_states, residual, self.norm)   # 或 SP 分支
```

### 4.3 GLM-5.4 `GlmLoopModel.forward`

```python
hidden_states, attn_in = embed(...)          # 同原版
residual = None
state = _GlmLoopState()                      # cycle_input, beta

for slot in range(P + K*L + C):              # 线性遍历所有 slot
    if slot in region_boundaries:            # (P, P+L, ..., P+(K-1)L, P+KL)
        hidden_states, residual = self._enter_region(slot, hidden_states, residual, state)
    hidden_states, residual = self.layers[slot](positions, hidden_states, residual, attn_in)
    attn_in = None

if C == 0:                                   # 没有 coda slot 可以「进入」，在这里补最后一次 commit
    hidden_states, residual = self._enter_region(P + K*L, ...)

final norm                                   # residual 为 None 时直接 norm，否则 fused_allreduce_rms_norm
```

和原版逐项对比：

| 项目 | 原版 | GLM-5.4 |
| --- | --- | --- |
| 循环对象 | N 个物理层 | P+K·L+C 个 slot，后续 cycle 的 slot 共享 cycle 0 的模块 |
| 每层调用 | `layer(positions, h, r, attn_in)` | **完全相同**，层内部没有任何 loop 分支 |
| 边界钩子 | 无 | `_enter_region`（见 4.4） |
| Top-K | 由 index group 处理 | 同样由 index group 处理，只是归属关系在构建期改过，forward 不涉及 |
| SP / PP / aux hidden | 支持 | 在 config 阶段拒绝，所以 forward 里删掉了这些分支 |
| 最终 norm | 永远 `fused_allreduce_rms_norm` | 最后一个区域刚 commit 过（C=0）时 residual 为 None，直接 norm |

### 4.4 `_enter_region(slot)` 的具体逻辑

```text
① 还原:  如果 residual 不为 None:  x = all_reduce(h) + r      （否则 h 本身就是真实值）

② 按 slot 的位置分三种情况:

   slot == P（进入 cycle 0）:
       不混合
       β₀ = σ(gate₀(rmsnorm(x)))          K≥2
       cycle_input = x;  h = x.clone()     K≥2

   slot == P + k·L, k ≥ 1（进入 cycle k）:
       x = commit(z = x, cycle_input, β)   混合上一个 cycle 的输出
       βₖ = σ(gateₖ(rmsnorm(x)))
       cycle_input = x;  h = x.clone()

   slot == P + K·L（进入 coda，或 C=0 时在 forward 末尾调用）:
       x = commit(...)                     最后一次混合
       cycle_input = β = None

③ 返回 (h, None)
```

K≥2 时，`commit` 固定使用学到的 gate：

```text
x_{k+1} = x_k + β_k · (z_k − x_k)
```

其中 `x_k` 是第 k 个 cycle 的输入（`cycle_input`），`z_k` 是第 k 个 cycle 的原始输出。

**为什么要 clone**：进入区域后的第一层会把输入直接当作 residual（`residual = hidden_states`），
之后 `fused_allreduce_rms_norm` 可能**原地**更新 residual。混合时需要原始的 `x_k`，所以先另存一份。
SGLang 有同样的 clone，原因也一样。

### 4.5 用例子走一遍（P=2, L=4, K=3, C=1，gated damp）

```text
embed → h, r=None
slot 0,1   prelude，正常执行（F，各自算 Top-K）
◆ slot 2   还原 x₀；β₀=gate₀(x₀)；cycle_input=x₀
slot 2..5  cycle 0：slot 2 算 Top-K → G2/buf2；3,4,5 复用
◆ slot 6   还原 z₀；x₁ = x₀ + β₀(z₀−x₀)；β₁=gate₁(x₁)；cycle_input=x₁
slot 6..9  cycle 1：权重是 slot 2..5 的；KV 是自己的；Top-K 读 G2（cycle 0 的结果）
◆ slot 10  还原 z₁；x₂ = x₁ + β₁(z₁−x₁)；β₂=gate₂(x₂)；cycle_input=x₂
slot 10..13 cycle 2：同上
◆ slot 14  还原 z₂；x₃ = x₂ + β₂(z₂−x₂)
slot 14    coda（物理层 6，F，自己算 Top-K → G3/shared）
final norm → lm_head
```

### 4.6 和 SGLang `_forward_glm_loop_range` 的逐项对比

| 关注点 | SGLang | vLLM（本实现） |
| --- | --- | --- |
| 入口 | `DeepseekV2Model.forward` 里 `if self.loop_layout is not None` 分支 | 子类直接重写 `forward`，原 forward 不改动 |
| 层循环 | `for i in range(start, end)`，每层根据区域走 3 个分支调用 | `for slot in range(...)`，每层只有一种调用方式 |
| cycle 0 的 Top-K | 层返回 `topk_indices`，必要时 `.clone()`，存入 `cycle0_topk[offset]` | 构建期分配独立 buffer + 独立 group，运行期什么都不做 |
| 后续 cycle 的 Top-K | `prev_topk_indices=cycle0_topk[offset]`，最后一圈用完置 None | 构建期挂到配对的 group，运行期什么都不做 |
| prelude/coda 相邻链 | 运行期传 `adjacent_topk` | 原版 group 机制 + 进入 coda 时恢复 group |
| IDLE 空 batch（DP attention） | 特判，构造空 Top-K | 不支持 DP attention 场景，未处理 |
| 边界 | `_enter_glm_loop_boundary` | `_enter_region`，逻辑一一对应，多了显式 all-reduce |
| C=0 | 没有显式处理（需要确认 SGLang 是否默认 C≥1） | forward 末尾补一次 commit |
| split prefill / PP | 支持 split interval（状态存进 `states` 字典） | 不支持 |
| 双 bank 注意力 | `nsa_backend._forward_glm_loop_dual_bank`（支持 bf16 / fp8 KV，flashmla_sparse / flashmla_kv） | `GlmLoopLaterCycleAttention`（只支持 bf16 KV + flashmla_sparse），见 4.7 |

### 4.7 后续 cycle 的双 bank 注意力（`nvidia/attention.py`）

后续 cycle 的 slot（例子里的 slot 6..13）在一次 softmax 里同时看两组 KV：

```text
prefix bank:  源层（配对的 cycle 0 slot）的 KV cache  @ cycle 0 的 Top-K 位置（2048 个）
window bank:  本 slot 自己的 KV cache              @ [pos-W+1, pos] 滑动窗口（W = loop_swa_window）
```

**调用位置**：只重写 `DeepseekV32Attention._sparse_indexer_and_attn` 里「调 attention kernel」这一段。
它前面的 q/kv 投影、RoPE、写本层 KV cache（`fused_norm_rope`），以及后面的 `W_UV` 上投影都和原版一样。
另外 `_use_sparse_mha` 固定返回 False，因为 dense/masked MHA 的 prefill 路径只能读一个 bank。
同时这也让 `_should_prepare_mqa_query` 为 True，保证 q 已经吸收了 `W_UK_T`。

```python
q = concat(ql_nope, q_pe)                                    # 与 forward_mqa 相同的打包方式，两个 bank 共用

# ① prefix bank：直接复用原版 BF16 路径
prefix_out, prefix_lse = impl._forward_bf16_kv(
    q, source_kv_cache,                                      # 源层的 KV（get_attention_context(源层 layer_name)）
    impl.topk_indices_buffer[:n],                            # = 配对 cycle 0 group 的 logical buffer
    source_metadata, H)

# ② window bank：自己构造逻辑索引，自己转换
window = positions[:, None] + arange(-(W-1), 1)              # 逻辑索引 = 请求内的 token 位置
window[window < 0] = -1
physical, lengths = triton_convert_req_index_to_global_index(req_id_per_token, block_table, window, ...)
window_out, window_lse = impl._bf16_flash_mla_kernel(q, flat_kv_rows(本层 KV), physical, lengths, H)

# ③ latent 空间按 LSE 合并，再统一乘 W_UV
merge_attn_states(attn_out, prefix_out, prefix_lse.T, window_out, window_lse.T)
output = bmm(attn_out, W_UV)
```

几个关键点：

- **为什么 window bank 不能走 `_forward_bf16_kv`**：decode 时它会调用 index group 的转换函数，
  而 group 只有第 0 号层（anchor）真正转换传入的索引，其余成员会**忽略传入的索引**，直接返回 group 缓存的结果。
  后续 cycle 的 slot 是 group 的非 0 号成员，所以 window 索引必须自己转换。
- **prefix bank 为什么正好对**：这个 slot 在构建期挂到了配对 cycle 0 slot 的 group，`topk_indices_buffer` 也是那个 group 的独立 buffer（见 3.2）。
  decode 时拿到的是 group 缓存的 physical 索引，prefill 时从 logical buffer 重新转换，两种情况得到的都是 cycle 0 的 Top-K。
  physical 索引是「KV 行号」，各个 MLA 层的 KV 布局相同，所以可以直接拿去读源层的 KV。
- **为什么在 latent 空间合并**：MQA 路径的输出是 `kv_lora_rank` 维的 latent，`W_UV` 是线性的，
  所以先合并再乘，和分别乘完再合并结果一致，还能省掉一次 bmm。
- **重叠的 token 不去重**：窗口和 Top-K 里都可能有同一个 token，它在 softmax 里会被算两次。
  这和 SGLang 一致（`loop_swa_prev_kv_overlap=true`，SGLang 注释："overlap duplicates stay distinct"）。
- **LSE 的底数**：已在 B200 上实测确认，两个 kernel 都返回**自然对数** LSE
  （`flash_mla_sparse_fwd` 的 `lse/logsumexp_ref = 1.00000`，fp8 的
  `flash_mla_with_kvcache` 是 `0.9993`，偏差来自 fp8 量化噪声）。
  `merge_attn_states` 正是按自然对数算的，所以直接用。
  SGLang 要 `×ln2` 是因为它用的是旧版 kernel。
- **Sink token**：GLM-5.4 的滑窗不保留 sink token，配置无需提供 `loop_swa_sink`。

和 SGLang 的差异：

| | SGLang | vLLM |
| --- | --- | --- |
| window 索引 | `build_glm_loop_window_slots` 直接查 `req_to_token` 得到 KV 位置 | 构造逻辑位置，再用 vLLM 标准的 block_table 转换 |
| padding 行 | 合并后用 `valid_rows` 清零 | 只计算前 `num_actual_tokens` 行，和原版 vLLM 处理方式一致 |
| 元数据复用 | `SGLANG_GLM_LOOP_REUSE_METADATA` 把 window 索引缓存到 batch 上 | 每个 slot 现算（窗口宽度小，开销不大）；以后可以按 forward 缓存 |
| 后续 cycle 的 KV | 可以放进 SWA pool，只保留窗口 | 普通的全量 MLA KV（显存更大，见第 6 节） |

#### 后端扩展点 `forward_sparse_bank`

双 bank 需要的能力是「对一组显式的 `(kv_cache, indices)` 跑一路 sparse attention，并把 LSE 返回」。
`forward_mqa` 做不到：它只读本层 cache 和 `topk_indices_buffer`，而且除 DCP 外会把 LSE 丢掉
（fp8 的 `_forward_fp8_kv_mixed_batch` 里是 `return out, None`）。
所以在 `FlashMLASparseImpl` 上加了两个方法：

```python
bank = impl.prepare_sparse_bank(topk_width)  # 构造期调用一次
out, lse = impl.forward_sparse_bank(
    bank, q, kv_cache, logical_topk, attn_metadata, via_index_group=...
)
```

它内部统一处理四件事：bf16 / fp8 的页布局（`flat_kv_row_view` vs `_fp8_kv_pages`）、
索引转换、输出形状归一化（都变成 `out [T,H,L]` + `lse [T,H]`）、全 −1 行置 `(0, -inf)`。

两个参数的作用：

- `via_index_group=True`：复用 index group 共享的那份转换结果 → prefix bank 拿到的就是 cycle 0 的 Top-K。
  `False` 则自己转 → window bank 必须用这个，否则 group 会把缓存的 cycle 0 结果返回给它。
- `prepare_sparse_bank(topk_width)` 要**按宽度各建一个**，它只持有跨 batch 不变的
  `cache_lens` 和 `dummy_block_table`。

fp8 的 `FlashMLASchedMeta` **不能缓存**：它 lazy 绑定 `(seq_len_q, topk)` 两者，之后换任何一个都会报
`sched_meta.config.topk must be equal to` 或 `sched_meta.config.s_q must be equal to seq_len_q`。
`seq_len_q` 每个 batch 都变，所以和原生的 per-batch metadata build 一样，每次调用重建；
实测 `get_mla_metadata()` 只要 **0.41 µs**（纯 Python 惰性对象），可以忽略。

#### 实测到的宽度约束

| kernel | 约束 |
| --- | --- |
| bf16 `flash_mla_sparse_fwd` | `topk >= 128` 且 `topk % 64 == 0`（实测 W=192 可以，W=64 和 W=100 报错） |
| fp8 `flash_mla_with_kvcache` | 无约束，W=64/192/320/2048/4096 全通过 |

config 里卡的是「128 的倍数」，对两者都安全，比 bf16 的实际要求略严。

#### config hook 对后端和 KV 布局的处理

B200（SM100）上 `GlmMoeDsaForCausalLM` 的 hook 会把 `auto` 的 KV 改成 `fp8_e4m3`，
而两个 sparse 后端支持的 KV 布局并不一样：

| 后端 | 支持的 KV dtype |
| --- | --- |
| `FLASHMLA_SPARSE`（双 bank 只在这里） | auto / bfloat16 / **fp8_ds_mla** / nvfp4_ds_mla |
| `FLASHINFER_MLA_SPARSE`（默认被选中） | auto / float16 / bfloat16 / fp8 / **fp8_e4m3** |

所以 K>1 时 hook 要做两件事，否则会在建层时才失败：

1. `attention_config.backend` 为空就设成 `FLASHMLA_SPARSE`，已指定别的则明确拒绝；
2. `fp8_e4m3` 在用户没显式指定 KV dtype 时换成 `fp8_ds_mla`（保留 SM100 默认用 fp8 KV 的意图），
   显式指定 `fp8_e4m3` 则报错并提示用 `fp8_ds_mla`。

---

## 5. 权重加载

```text
checkpoint 名字
  │ remap_glm_loop_weight_name()   在 GlmLoopForCausalLM.load_weights 里，先于 DSA loader
  │   model.layers.{0..P+L-1}.*    → 不变
  │   model.layers.{P+L..P+L+C-1}  → + (K-1)·L    （coda 平移）
  │   model.layers.{≥P+L+C}.*      → 丢弃         （MTP 层）
  │   loop_region_gate_1_{i}.*     → model.loop_damp_gates.{i}.*
  ▼
AutoWeightsLoader → DeepseekV32Model.load_weights（原样复用）
```

- 必须先 remap：DSA loader 用 `num_hidden_layers`（已展开为 15）判断 MTP 层。物理 MTP 层的编号是 7，小于 15，不先丢掉就会被当成普通 slot 加载。
- 后续 cycle 的 slot 名字不会出现在 checkpoint 里，它们的参数也不会出现在 `named_parameters()` 里（模块去重了），所以严格加载检查不会报缺失。
- 每个 cycle 的 gate 必须完整提供 weight 和 bias；缺失 gate 直接报错。

---

## 6. 已知风险和待确认事项

1. GLM-5.4 架构的自动选择已经过配置测试和真实 checkpoint 验证。
2. 量化排除项在创建 quant config 前展开，配置测试覆盖了该顺序。
3. 同一个 FusedMoE 对象在一次 forward 里被调用 K 次，是否有按层的运行期状态（统计、buffer 复用等）。
4. 清空 `_dense_mha_metadata_layer_name` 是否足以保证 indexer 一定运行。
5. 构建时后续 cycle 的 slot 不再分配 MoE，只有 MLA 的几个投影会先建一次再换掉，峰值很小。
   **代价**：`GlmLoopModel.__init__` 和 `GlmLoopLaterCycleDecoderLayer.__init__` 都是对父类构造函数的镜像，
   上游以后改 `DeepseekV32Model.__init__` 或 `DeepseekV32DecoderLayer.__init__` 时（比如新增属性），要手动同步过来。
6. 每个 cycle 0 anchor 一块 logical buffer：freq=1 时 L 块，`max_num_batched_tokens=8192` 时每块 64MB。
7. fp8 KV 如果带 per-layer `k_scale`，后续 cycle 的 slot 不会从 checkpoint 拿到 scale，当前依赖 scale=1.0。
8. ~~LSE 底数~~：已实测确认两个 kernel 都是自然对数，见 4.7。
9. **后续 cycle 的 KV 显存**：每个后续 cycle 的 slot 都是全量 MLA KV，实际只用得到最近 W 个 token。
   K=2 时 KV 显存约为 (P+2L+C)/(P+L+C) 倍。改用 sliding-window KV spec 可以省下来，
   但会出现多个 KV cache group，prefix bank 的索引就不能再和本层共用 block_table。
10. **fp8 的两 bank 都走 mixed-batch 语义**（整批当一个 batch + 显式 indices），
    `forward_sparse_bank` 自建元数据，不依赖 `attn_metadata.fp8_extra_metadata`。
    这对 prefill 和 decode 都正确，但在每卡头数 ≥ 32 时，原生路径会走 bf16 prefill kernel，
    那条路可能更快；双 bank 这里没有走，属于**未测的性能差异**，不是正确性问题。
