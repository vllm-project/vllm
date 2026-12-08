# 在 RTX PRO 6000 上运行 Qwen4Exp 与 DFlash2

本入口面向单张 NVIDIA RTX PRO 6000 Blackwell Server Edition（SM120）、Linux x86-64、Python 3.12 和 CUDA 13。当前端固定 vLLM 0.35.0rc1.dev387、FlashInfer 0.7.6.post1、PyTorch 2.14.0+cu130、Triton 3.8.0。历史冻结性能记录来自 N184。默认使用 NVFP4 W4A16 草稿主干、动态树、V8/KC6 以及 r128 SPH4 候选头。每次请求采用贪心解码。完整的服务调用、可选树模式和验证结果都使用同一份模型配置。

## 安装与权重

下面的命令从仓库根目录执行。在有空间的工作目录设置 `WORK`，其中的 Python 环境、模型和缓存会跨次运行复用。基础 wheel 的提交为 `aa151b40925e42a20c79475660c3d84555687af9`。它提供兼容的 vLLM 扩展，当前检出的集成分支提供 Python 实现。

```bash
EXAMPLE=examples/offline_inference/qwen4exp_dflash2
: "${WORK:?set WORK to a directory with room for 100 GiB of target weights and runtime caches}"
mkdir -p "$WORK"
export HF_HOME="$WORK/huggingface" UV_CACHE_DIR="$WORK/uv-cache" XDG_CACHE_HOME="$WORK/cache"
bash "$EXAMPLE/prepare_runtime.sh" "$WORK/env"
source "$WORK/env/bin/activate"
export CUDA_HOME="$WORK/env/cuda_home" PATH="$WORK/env/cuda_home/bin:$PATH"

hf download local-inference-lab/Qwen3.8-Flash-Next-NVFP4 --revision 6c01ac378d22f6652c9f392c87700496eca8e5dc --local-dir "$WORK/target"
hf download incoai/Qwen3.8-Flash-Next-DFlash2 --revision a22a1744e85c17364dcc54a6a420af7135d4c7f6 --local-dir "$WORK/draft"
```

在构建机上生成 SM120 原生代码。安装脚本设置 `VLLM_PRECOMPILED_WHEEL_COMMIT`，固定的 N387 扩展与分支的 Python、16 个目标 cubin、7 个 DDTree 二进制及清单一同打包进正常安装的 vLLM wheel。可设置 `VLLM_PRECOMPILED_WHEEL_LOCATION` 指向已下载的官方 wheel。运行时的 FlashInfer 和 Triton 会复用同一块卡和 CUDA 架构的缓存。构建手写目标算子的工具与构建树库的工具都有独立的输出目录。

两版实测参考配置均使用 `EngramConfig(cpu_offload=True)`。打包的 PLE n-gram 词表位于页锁定的主机内存，PLE 的 K/V 投影权重保留在 GPU 上，投影计算也在 GPU 执行。

公开目标快照的 `HYBRID.json` 记录基干及替换权重的原始来源。该 revision 的 58 个运行相关文件与实测清单一致，共 106,390,809,883 字节，包含 45 个 LFS 文件。旧 checkpoint 与该快照逐文件复核均通过 SHA-256。完整性检查可在 `check` 时添加 `--verify-weights`，它也会读取并校验 Drafter 的 1.2 GB 权重。

## 启动服务

按照 [草稿配置和校准说明](draft/README_zh.md) 生成 SPH4 校准文件后显式传入路径。既有的 r128 PyTorch 校准文件也可读取。完整词表 BF16 候选头使用 `--head bf16`，可以直接开始生成。

```bash
ARGS=(--model "$WORK/target" --drafter "$WORK/draft" --factor "$WORK/factors/sph4_dfl_r128_s32768.safetensors")
python "$EXAMPLE/full_stack.py" check "${ARGS[@]}"
python "$EXAMPLE/full_stack.py" serve "${ARGS[@]}" --cache "$WORK/cache" --host 127.0.0.1 --port 8114
```

客户端使用服务名 `q38`，向 `/v1/chat/completions` 提交请求，设置 `temperature=0`。独立运行一次冒烟检查，可使用同样的 `ARGS`、一个空闲端口和一个全新结果目录。脚本启动服务，发出中英文贪心请求，写入证据后结束此次服务。

```bash
python "$EXAMPLE/full_stack.py" smoke "${ARGS[@]}" --width 8 --tree device --cache "$WORK/cache" --output "$WORK/smoke-v8" --port 8115
```

| 验证宽度 | 树规格 | KC | 可选路径 |
| --- | --- | --- | --- |
| 8 | dynamic:7:7:2 | 6 | device；带修复的 V8 原生树 |
| 16 | dynamic:15:7:4 | 4 | device 或 native；设备检验或主机检验 |
| 32 | dynamic:31:7:6 | 4 | native；主机检验 |
| 64 | dynamic:63:7:10 | 4 | native；主机检验，max-num-seqs 为 2 |

所有宽度都可选 `--tree frozen`，使用参考实现中的两个 Triton 树算子。冒烟检查在 `replies.json` 中保存实际输入和输出 ID 以及逐步 draft/accept，核对 `result.json` 中服务图的实际未填充宽度。为验证所选树确实执行，它在另一条真实请求期间使用 vLLM 的 CUDA profiler 接口，保存 `tree-kernels.json` 和底层 trace。使用 `--target-only` 可运行同一模型的独立贪心对照。输入共享前缀衡量两条请求的相同输入部分，输出质量须另与目标基线的生成 token 对比。

## 当前分支实测

运行代码为 `2695b06959`，基础扩展来自 `aa151b4092`。在单张 RTX PRO 6000 Blackwell Server Edition 上，各配置使用同样两条输入，分别生成 96 个英文和中文输出 token。表中的前缀长度以同卡同版本独立运行的 target-only 为准。V 是包含根的验证行数。

| 草稿主体 / 词表头 | 实际建树 | V | 接受 / 提出 | 与 target-only 相同的前缀（英文 / 中文） |
| --- | --- | ---: | ---: | ---: |
| target-only | 关闭推测 | 1 | — | 96 / 96 |
| NVFP4 / SPH4-r128 | device | 8 | 136 / 385 | 19 / 3 |
| NVFP4 / SPH4-r128 | device | 16 | 142 / 765 | 63 / 3 |
| NVFP4 / SPH4-r128 | native | 32 | 141 / 1,581 | 19 / 3 |
| NVFP4 / SPH4-r128 | native | 64 | 138 / 3,402 | 19 / 3 |
| NVFP4 / 稠密 NVFP4 | frozen | 8 | 134 / 392 | 19 / 3 |
| BF16 / SPH4-r256 | frozen，加 PLE K/V | 8 | 137 / 427 | 96 / 3 |
| NVFP4 / 全词表 BF16 | fused | 8 | 134 / 413 | 19 / 3 |

在第二张同型号 GPU 上，guarded V8 与 frozen V8 各运行 58 次建树。两条回复的 192 个 token、每一步前 20 名目标分数、接受节点与深度全部相同。对于英文输出索引 19，target-only 给 8722 和 14235 都打 19.25 分，V8 分别打 19.125 和 19.25 分。对于中文索引 3，target-only 给 99986 和 35760 打 22.5 和 22.375 分，V8 打 22.5 和 22.625 分。两个请求均在首个 V8 验证根就能观察到分数差异。首个有分差的算子尚待定位。

另一次按公开校准步骤重新生成两份因子，440 条请求全部完成，生成 70,589 个 token，写入 141,645 行 hidden states。新 r128 的组合服务同时使用 NVFP4 主体、fused V8 和 PLE K/V。在两条请求中共接受 138/385 个提议 token，同一条额外请求的 trace 捕获 4 次 `q38_async_v8` 和 3 次 `q38_ple_kv_v8`。复现该组合可在前面的 `smoke` 命令使用 `--width 8 --body nvfp4 --head sph4-r128 --tree fused --ple-kv-v8`，并提供新 r128 的 `--factor`。

### 当前安装的吞吐与数学题对照方法

同一张 GPU 顺序启动四个全新服务，顺序为 target-only、frozen V8、frozen V8、target-only。两个 V8 服务使用刚拟合的 r128、NVFP4 主体和双核 frozen 建树，PLE 专用投影关闭。每个服务串行提交 4 条热身，再发送 32 条计时请求。吞吐是实际输出 token 总数除以逐请求 HTTP 用时之和，包含请求的 prefill 与 decode。公开请求均关闭 thinking，温度与 seed 都为 0，计时请求设置 `max_tokens=128`、`ignore_eos=true`。

计时集按 MT、MT、HumanEval、GSM8K 的顺序循环八轮。MT 使用题目的第一轮提问。HumanEval 在原始 prompt 前加 `Complete the following Python function. Return the full implementation.` 与两个换行；GSM8K 在原题后换行并加 `Please reason step by step, and put your final answer within \boxed{}.`。以下数据表的行号均从 0 开始。

| 公开来源 | 计时题 ID 或行号 | 热身 ID 或行号 |
| --- | --- | --- |
| [MT-Bench 题集](https://github.com/lm-sys/FastChat/blob/b21d0f780ca4472a13714262a0790f2ee1ade659/fastchat/llm_judge/data/mt_bench/question.jsonl) | question_id 160, 152, 155, 86, 158, 108, 85, 144, 150, 99, 114, 81, 139, 110, 156, 154 | 149, 94 |
| [HumanEval 的 test split](https://huggingface.co/datasets/openai/openai_humaneval/tree/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544) | 13, 111, 141, 60, 99, 33, 161, 114 | 134 |
| [GSM8K 的 main/test](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main) | 949, 912, 1065, 1209, 698, 1124, 376, 164 | 470 |

每个服务在计时结束后用正常 EOS、最多 1,024 个输出 token 回答同一组 50 道 GSM8K test 题。行号从 1,318 递减到 1,268，跳过 1,298。题目与测速和校准集均已去重。主评分使用答案中最后一个显式 `\boxed{数字}`，去除货币符号、千位分隔符后与金标作十进制精确比较。没有有效答案框的题目计错。四次运行共用这 50 道题。

同一卡四个独立服务的吞吐依次为 130.81、354.90、355.47、147.99 输出 tok/s。target-only 两轮共输出 8,192 个 token，用时 58.990 秒；公开 r128 的 frozen V8 两轮同样输出 8,192 个，用时 23.064 秒。合计 **138.87 → 355.19 tok/s，2.56 倍**。两次配对增益分别为 +171.31% 和 +140.20%。按来源对 32 个提示配对重采样得到 +155.77% 的 95% 区间 [+128.17%, +194.55%]，该区间以这四个进程为条件。一条 HumanEval 请求解释了两次 target-only 计时差异的绝大部分，从四臂同时剔除该题的敏感性结果为 2.37 倍。两次配对均有 14/32 条计时输出全文 token 一致，各配置自身重复均为 32/32。

同一组 50 道未参与校准的 GSM8K test 题，四次均为 49/50，均无截断或缺失数值答案。两种配置的 50 个最终数值答案逐题相同，其中 26 条完整输出 token 也相同。此处测得的是单卡、并发 1 的完整 frozen V8 对同安装 target-only 的收益；相对上游已有线性 DFlash2 的增量及各单项贡献需独立对照。

## 历史测量

冻结的 E8 记录覆盖 15 组单卡配置、960 条混合和中文请求以及 45 个 32K 上下文的解码窗口。V8/KC6 的混合集均值为 330.2 tok/s，中文集为 245.8 tok/s。V16、V32、V64 的对应均值为 314.7/229.6、258.5/187.7、209.6/151.2 tok/s。历史跑分使用 frozen 树；使用可选树的服务需保留自己的实测记录。给定包含 15 个子目录的原始请求归档可独立重算。

```bash
python "$EXAMPLE/audit_receipts.py" "$ARCHIVE" --output "$WORK/historical-evidence.json"
```

## 在 CPU 上准备 FlashInfer GDN 缓存

普通服务默认允许 FlashInfer 在首次遇到 GDN prefill 形状时编译。需要禁止服务侧 FlashInfer JIT 时，在 Linux x86_64 CPU 主机使用部署时的同一个 Python 环境，以空的可写目录作为缓存。

```bash
export FLASHINFER_WORKSPACE_BASE="$WORK/flashinfer"
python "$EXAMPLE/prepare_gdn_cache.py" --workspace "$FLASHINFER_WORKSPACE_BASE"
python "$EXAMPLE/prepare_gdn_cache.py" --workspace "$FLASHINFER_WORKSPACE_BASE" --check-only
export FLASHINFER_DISABLE_JIT=1
python "$EXAMPLE/full_stack.py" serve "${ARGS[@]}" --cache "$WORK/cache"
```

这个示例为 RTX PRO 6000 Blackwell Server Edition、16 个 key heads、48 个 value heads 和 head dimension 128 准备普通、分块和带状态检查点的 GDN prefill。清单位于缓存目录的 `qwen4exp-gdn-checked.json`，记录内核对象 SHA-256、CuTe 编译栈指纹和 FlashInfer 源码哈希。重新安装 Torch、CUTLASS 或 TVM-FFI 后，在新环境重新执行两条准备命令。其他模型形状需要各自的缓存。vLLM 的图捕获和 Triton 编译设置独立于 `FLASHINFER_DISABLE_JIT`。
