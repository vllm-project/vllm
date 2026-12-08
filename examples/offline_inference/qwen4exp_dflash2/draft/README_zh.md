# Qwen3.8 DFlash2 的草稿模型、词表头和动态树

默认采用线上 W4A16 NVFP4 草稿主体、校准的稀疏词表头和冻结的双核建树。启动入口通过 `settings.py` 生成 speculative_config 和草稿环境。可在同一集成 checkout 比较 BF16 全词表、稠密 NVFP4 私有头、SPH4 r128 或 r256，以及四档 verify 宽度。模型、提示语料、采集的 hidden 和校准表均由运行者取得或生成。

## 模型与输入

目标模型为 `local-inference-lab/Qwen3.8-Flash-Next-NVFP4@6c01ac378d22f6652c9f392c87700496eca8e5dc`。该版本的模型卡指向 Qwen Community License 1.0，历史目标目录中的 `HYBRID.json` 和已缓存 HF 快照逐字节相同。草稿为 `incoai/Qwen3.8-Flash-Next-DFlash2@a22a1744e85c17364dcc54a6a420af7135d4c7f6`，其模型卡标注 Apache-2.0，历史 safetensors SHA256 为 `d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f`。[目标模型](https://huggingface.co/local-inference-lab/Qwen3.8-Flash-Next-NVFP4) · [目标许可](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/LICENSE) · [草稿模型卡](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/blob/a22a1744e85c17364dcc54a6a420af7135d4c7f6/README.md)

下列命令从集成仓的 draft 示例目录运行。将 `HF_HOME` 指向有足够空间的缓存，`work` 指向可写目录。若已有两份对应快照，可以直接把 `target` 和 `draft` 设成其绝对目录。这里的 `hf` 来自 huggingface_hub。

```bash
work="$PWD/calibration-work"
target="$work/target"
draft="$work/dflash2"
mkdir -p "$work"
hf download local-inference-lab/Qwen3.8-Flash-Next-NVFP4 --revision 6c01ac378d22f6652c9f392c87700496eca8e5dc --local-dir "$target"
hf download incoai/Qwen3.8-Flash-Next-DFlash2 --revision a22a1744e85c17364dcc54a6a420af7135d4c7f6 --local-dir "$draft"
```

## 生成校准表

可以提供自己的 UTF-8 JSONL，每行有一个字符串字段 `prompt`。复现实验中的提示集时，`calibration_prompts.py` 从四个固定的公开数据集版本用种子 7 抽取 440 条。该工具使用 pyarrow 和 huggingface_hub，支持通过 `--raw-dir` 指定离线镜像。重建文件的 SHA256 应为 `1da0747ce6e57abff52d8751c9b321cdca7b344c56f35da4d39ae4faf51faaa2`。四个数据集各有自己的使用条件，例如 Stanford Alpaca 标为 CC BY-NC 4.0。仓库只提供选择算法及来源版本。[Stanford Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) · [CodeAlpaca](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) · [Alpaca 中文](https://huggingface.co/datasets/shibing624/alpaca-zh) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k)

```bash
uv pip install --python "$VIRTUAL_ENV/bin/python" -r ../reference/calibration.txt
python calibration_prompts.py --output "$work/prompts.jsonl"
python prepare_sph4.py collect --target "$target" --draft "$draft" --prompts "$work/prompts.jsonl" --dump-dir "$work/hidden"
python prepare_sph4.py fit --target "$target" --dump-dir "$work/hidden" --rank 128 --static 32768 --output "$work/factors/sph4_dfl_r128_s32768.safetensors"
python prepare_sph4.py fit --target "$target" --dump-dir "$work/hidden" --rank 256 --static 32768 --output "$work/factors/sph4_dfl_r256_s32768.safetensors"
export Q38_SPH4_FACTORS_DIR="$work/factors"
python settings.py --width 8 --tree frozen --model "$draft" --head sph4-r128
```

采集前请退出使用同一块 GPU 的服务，保留安装步骤激活的 Python 环境。采集在集成的正常 DFlash2 `LLM.chat` 入口执行，使用 eager 模式、共享 BF16 target 头和稠密 BF16 草稿，默认每批 16 条、每条最多 192 个生成 token。采集端输出本次模型、提示文件 SHA 和样本数。拟合端分块读入 hidden 和 BF16 源权重，按 BF16 top-16 频次选静态 ID，按激活二阶矩和词表权重求最优加权低秩分解。文件是含 `P`、`V`、`static` 和元数据的 safetensors。历史服务通过 OpenAI chat 端点并发收集 149,429 行，使用相同提示仍可能出现调度和浮点差异；新拟合表要重新测量接受长度和吞吐。已生成的本地 `.pt` 文件也能通过显式 `weights_only=True` 和张量形状/ID 检查加载。更换目标权重或 drafter 后应重新采集和拟合。

## 运行配置和回退

| 选择 | 实际行为 |
|---|---|
| `--head bf16`、`--head nvfp4` | 使用共享 BF16 全头或原生全词表 NVFP4 私有头；两个模式不读取 SPH4 文件。 |
| `--head sph4-r128`、`--head sph4-r256` | 从 BF16 源头派生私有 NVFP4 行。默认优先读同名 safetensors，也可用 `--factors` 指定受支持的文件。 |
| `--body nvfp4` | `speculative_config.quantization="nvfp4_w4a16"` 在加载时把草稿线性权重量化为 E2M1 + E4M3 ×16。合格且对齐的 BF16 小矩阵（1 至 16 行）走 SM120 专用 q38_fp4gemv，其余形状执行原生 W4A16。安装阶段若专用 cubin 加载失败，需检查构建或在服务环境将 `Q38_DFP4=0` 以运行原生 W4A16。 |
| `--width 8/16/32/64` | 四档树对应 `dynamic:7:7:2`、`dynamic:15:7:4`、`dynamic:31:7:6`、`dynamic:63:7:10`。V8 使用每父节点 6 个候选，其余档位为 4。 |
| `--tree frozen/native/device` | frozen 使用双 Triton。native 在 V8 使用受保护的 KC6，在 16/32/64 使用可选原生宽度核。device 提供 V8、V16 的设备端保护。相关 CUDA 源和对应构建由集成仓的 verify 组件提供。 |
| `Q38_DFA=1` | 合格的短、非因果草稿注意力走 split-KV Triton，未匹配条件的调用沿已有 FlashAttention 分派。 |

原历史表 r128、r256 的二进制 SHA256 分别为 `de2ecc652df6ab0c96b10f76a8147794a2505e036b78c747ed35bc36cabc3f4b` 和 `910f96d7c085ed1378a0d68533c73a48f4ea4b8397b1559ce0f6e78b5dc0e8cc`。这是本机对照记录。完整服务选项还需使用集成的 target verify、调度及缓存配置。
