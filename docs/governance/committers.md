# Committers

This document lists the current committers of the vLLM project and the core areas they maintain.
Committers have write access to the vLLM repository and are responsible for reviewing and merging PRs.
You can also refer to the [CODEOWNERS](https://github.com/vllm-project/vllm/blob/main/.github/CODEOWNERS) file for concrete file-level ownership and reviewers. Both these documents and the CODEOWNERS file are living documents and they complement each other.

## Active Committers

We try to summarize each committer's role in vLLM in a few words. In general, vLLM committers cover a wide range of areas and help each other in the maintenance process.
Please refer to the later section about Area Owners for exact component ownership details.
Sorted alphabetically by GitHub handle:

- [@aarnphm](https://github.com/aarnphm): Structured output
- [@AndreasKaratzas](https://github.com/AndreasKaratzas): ROCm / AMD GPU integration, CI
- [@ApostaC](https://github.com/ApostaC): Connectors, offloading
- [@bbrowning](https://github.com/bbrowning): Tool use and reasoning parser
- [@benchislett](https://github.com/benchislett): Engine core and spec decode
- [@bigPYJ1151](https://github.com/bigPYJ1151): Intel CPU/XPU integration
- [@BoyuanFeng](https://github.com/BoyuanFeng): Compilation, CUDAGraph
- [@BugenZhao](https://github.com/BugenZhao): Rust frontend
- [@chaunceyjiang](https://github.com/chaunceyjiang): Tool use and reasoning parser
- [@DarkLight1337](https://github.com/DarkLight1337): Multimodality, API server
- [@dllehr-amd](https://github.com/dllehr-amd): AMD integration
- [@esmeetu](https://github.com/esmeetu): developer marketing, community
- [@Fangzhou-Ai](https://github.com/Fangzhou-Ai): AMD GPU / ROCm integration, performance
- [@gau-nernst](https://github.com/gau-nernst): Kernels and performance
- [@gshtras](https://github.com/gshtras): ROCm / AMD GPU integration
- [@gty111](https://github.com/gty111): Multimodal EPD, encoder cache transfer
- [@Harry-Chen](https://github.com/Harry-Chen): Build, CI, CUDA architecture
- [@heheda12345](https://github.com/heheda12345): Hybrid memory allocator
- [@hickeyma](https://github.com/hickeyma): API server
- [@hmellor](https://github.com/hmellor): Hugging Face integration, documentation
- [@hongxiayang](https://github.com/hongxiayang): AMD GPU / ROCm integration
- [@houseroad](https://github.com/houseroad): Engine core and Llama models
- [@Isotr0py](https://github.com/Isotr0py): Multimodality, new model support
- [@ivanium](https://github.com/ivanium): KV Connector and offload
- [@jeejeelee](https://github.com/jeejeelee): LoRA, new model support
- [@jikunshang](https://github.com/jikunshang): Intel CPU/XPU integration
- [@jperezdealgaba](https://github.com/jperezdealgaba): Security
- [@khluu](https://github.com/khluu): CI infrastructure
- [@LucasWilkinson](https://github.com/LucasWilkinson): Kernels and performance
- [@markmc](https://github.com/markmc): Observability
- [@MatthewBonanni](https://github.com/MatthewBonanni): Kernels and performance
- [@mgoin](https://github.com/mgoin): Quantization and performance
- [@NickLucche](https://github.com/NickLucche): KV connector
- [@njhill](https://github.com/njhill): Distributed, API server, engine core
- [@noooop](https://github.com/noooop): Pooling models
- [@orozery](https://github.com/orozery): KV Connector and offload
- [@pavanimajety](https://github.com/pavanimajety): NVIDIA GPU integration
- [@ProExpertProg](https://github.com/ProExpertProg): Compilation, startup UX
- [@robertgshaw2-redhat](https://github.com/robertgshaw2-redhat): Core, distributed, disagg
- [@sfeng33](https://github.com/sfeng33): Tool use and reasoning parser
- [@shen-shanshan](https://github.com/shen-shanshan): AMD GPU / ROCm integration, multimodality, ViT CUDA graph
- [@simon-mo](https://github.com/simon-mo): Project lead, API entrypoints, community
- [@taneem-ibrahim](https://github.com/taneem-ibrahim): Pooling models
- [@tdoublep](https://github.com/tdoublep): State space models
- [@tjtanaa](https://github.com/tjtanaa): AMD GPU integration
- [@tlrmchlsmth](https://github.com/tlrmchlsmth): Kernels and performance, distributed, disagg
- [@tomeras91](https://github.com/tomeras91): MoE, Mamba, Ray
- [@vadiklyutiy](https://github.com/vadiklyutiy): CI, performance, kernels
- [@WoosukKwon](https://github.com/WoosukKwon): Project lead, engine core
- [@wangxiyuan](https://github.com/wangxiyuan): Platform, KV cache, Mooncake
- [@wzhao18](https://github.com/wzhao18): Kernels and performance, KV offloading
- [@xinli-sw](https://github.com/xinli-sw): Quantization and model support
- [@xuechendi](https://github.com/xuechendi): Intel CPU/XPU integration, KV connector
- [@yaochengji](https://github.com/yaochengji): TPU integration
- [@yewentao256](https://github.com/yewentao256): Kernels and performance
- [@Yikun](https://github.com/Yikun): Pluggable hardware interface
- [@youkaichao](https://github.com/youkaichao): Project lead, distributed, compile, community
- [@ywang96](https://github.com/ywang96): Multimodality, benchmarks
- [@zhuohan123](https://github.com/zhuohan123): Project lead, RL integration, numerics
- [@ZJY0516](https://github.com/ZJY0516): State space models, spec decode, new model support
- [@zou3519](https://github.com/zou3519): Compilation
- [@zyongye](https://github.com/zyongye): MoE kernels and quantization

### Emeritus Committers

Committers who have contributed to vLLM significantly in the past (thank you!) but no longer active:

- [@22quinn](https://github.com/22quinn): RL API
- [@alexm-redhat](https://github.com/alexm-redhat): Performance
- [@andoorve](https://github.com/andoorve): Pipeline parallelism
- [@cadedaniel](https://github.com/cadedaniel): Speculative decoding
- [@comaniac](https://github.com/comaniac): KV cache management, pipeline parallelism
- [@KuntaiDu](https://github.com/KuntaiDu): KV Connector
- [@LiuXiaoxuanPKU](https://github.com/LiuXiaoxuanPKU): Speculative decoding
- [@luccafong](https://github.com/luccafong): Llama models, speculative decoding, distributed
- [@patrickvonplaten](https://github.com/patrickvonplaten): Mistral models, new model support
- [@pcmoritz](https://github.com/pcmoritz): MoE
- [@rkooo567](https://github.com/rkooo567): Chunked prefill
- [@ruisearch42](https://github.com/ruisearch42): Pipeline parallelism, Ray Support
- [@russellb](https://github.com/russellb): Structured output, engine core, security
- [@sighingnow](https://github.com/sighingnow): Qwen models, new model support
- [@sroy745](https://github.com/sroy745): Speculative decoding
- [@Yard1](https://github.com/Yard1): kernels and performance
- [@yeqcharlotte](https://github.com/yeqcharlotte): Benchmark, Llama models
- [@zhisbug](https://github.com/zhisbug): Arctic models, distributed

## Area Owners

This section breaks down the active committers by vLLM components and lists the area owners.
If you have PRs touching the area, please feel free to ping the area owner for review.

### Engine Core

- Scheduler: the core vLLM engine loop scheduling requests to next batch
    - @WoosukKwon, @robertgshaw2-redhat, @njhill, @heheda12345
- KV Cache Manager: memory management layer within scheduler maintaining KV cache logical block data
    - @heheda12345, @WoosukKwon
- AsyncLLM: the zmq based protocol hosting engine core and making it accessible for entrypoints
    - @robertgshaw2-redhat, @njhill
- ModelRunner, Executor, Worker: the abstractions for engine wrapping model implementation
    - @WoosukKwon, @tlrmchlsmth, @heheda12345, @LucasWilkinson, @ProExpertProg, @MatthewBonanni
- KV Connector: Connector interface and implementation for KV cache offload and transfer
    - @robertgshaw2-redhat, @njhill, @NickLucche, @ApostaC, @ivanium, @orozery
- Distributed, Parallelism, Process Management: Process launchers managing each worker, and assign them to the right DP/TP/PP/EP ranks
    - @youkaichao, @njhill, @WoosukKwon
- Collectives: the usage of nccl and other communication libraries/kernels
    - @tlrmchlsmth, @youkaichao
- Multimodality engine and memory management: core scheduling and memory management concerning vision, audio, and video inputs.
    - @ywang96, @DarkLight1337
- EC Connector: Transfers multimodal encoder outputs between encoder and prefill workers.
    - @gty111

### Model Implementations

- Model Interface: The `nn.Module` interface and implementation for various models
    - @zhuohan123, @mgoin, @simon-mo, @houseroad, @ywang96 (multimodality), @jeejeelee (lora)
- Pooling models: Embeddings, classification, reward modeling, and scoring
    - @noooop, @taneem-ibrahim
- Logits Processors / Sampler: The provided sampler class and pluggable logits processors
    - @njhill, @houseroad
- Custom Layers: Utility layers in vLLM such as rotary embedding and rms norms
    - @ProExpertProg
- Attention: Attention interface for paged attention
    - @WoosukKwon, @LucasWilkinson, @heheda12345, @MatthewBonanni
- FusedMoE: FusedMoE kernel, Modular kernel framework, EPLB
    - @tlrmchlsmth
- Quantization: Various quantization config, weight loading, and kernel.
    - @mgoin, @Isotr0py, @yewentao256, @zyongye, @xinli-sw
- Custom quantized GEMM kernels (cutlass_scaled_mm, marlin, machete)
    - @tlrmchlsmth, @LucasWilkinson
- Multi-modal Input Processing: Components that load and process image/video/audio data into feature tensors
    - @DarkLight1337, @ywang96, @Isotr0py
- torch compile: The torch.compile integration in vLLM, custom passes & transformations
    - @ProExpertProg, @zou3519, @youkaichao, @BoyuanFeng
- State space models: The state space models implementation in vLLM
    - @tdoublep, @tlrmchlsmth, @ZJY0516, @tomeras91
- Reasoning and tool calling parsers
    - @chaunceyjiang, @aarnphm, @sfeng33, @bbrowning

### Entrypoints

- LLM Class: The LLM class for offline inference
    - @DarkLight1337
- API Server: The OpenAI-compatible API server
    - @DarkLight1337, @njhill, @aarnphm, @simon-mo, @heheda12345 (Responses API)
- Rust Frontend: The experimental API server in Rust
    - @BugenZhao, @njhill
- Batch Runner: The OpenAI-compatible batch runner
    - @simon-mo

### Features

- Spec Decode: Covers model definition, attention, sampler, and scheduler related to n-grams, EAGLE, and MTP.
    - @WoosukKwon, @benchislett, @MatthewBonanni
- Structured Output: The structured output implementation
    - @aarnphm
- RL: The RL related features such as collective rpc, sleep mode, etc.
    - @youkaichao, @zhuohan123
- LoRA: @jeejeelee
- Observability: Metrics and Logging
    - @markmc, @robertgshaw2-redhat, @simon-mo

### Code Base

- Config: Configuration registration and parsing
    - @hmellor
- Documentation: @hmellor, @DarkLight1337, @simon-mo
- Benchmarks: @ywang96, @simon-mo
- CI, Build, Release Process: @khluu, @njhill, @simon-mo, @Harry-Chen, @vadiklyutiy
- Security: @jperezdealgaba

### External Kernels Integration

- FlashAttention: @LucasWilkinson, @MatthewBonanni
- FlashInfer: @LucasWilkinson, @mgoin, @WoosukKwon, @MatthewBonanni, @wzhao18
- Blackwell Kernels: @mgoin, @yewentao256
- DeepEP/DeepGEMM: @mgoin, @yewentao256
- FlashKDA: @gau-nernst

### Integrations

- Hugging Face: @hmellor, @Isotr0py
- Ray: (unowned)
- NIXL: @robertgshaw2-redhat, @NickLucche

### Hardware

- Plugin Interface: @youkaichao, @Yikun, @wangxiyuan
- NVIDIA GPU: @pavanimajety, @wzhao18
- AMD GPU: @gshtras, @tjtanaa, @hongxiayang, @shen-shanshan, @AndreasKaratzas, @Fangzhou-Ai
- Intel CPU/GPU: @jikunshang, @bigPYJ1151, @xuechendi
- Google TPU: @yaochengji

### Ecosystem Projects

- Ascend NPU: [@wangxiyuan](https://github.com/wangxiyuan) and [see more details](https://vllm-ascend.readthedocs.io/en/latest/community/contributors.html#maintainers)
- Intel Gaudi HPU [@xuechendi](https://github.com/xuechendi) and [@iboiko-habana](https://github.com/iboiko-habana)
- Semantic Router: [@xunzhuo](https://github.com/xunzhuo), [@rootfs](https://github.com/rootfs) and [see more details](https://vllm-semantic-router.com/community/team)
