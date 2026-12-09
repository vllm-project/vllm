# 为 DFlash2 生成稀疏词表头校准表

稀疏词表头需要一份和目标模型及 drafter 配套的校准表。采集脚本先用稠密 BF16 草稿和目标词表头运行普通 DFlash2 请求，再用草稿隐状态和目标 BF16 词表权重拟合低秩投影及静态词表。拟合结果写入 safetensors。

从仓库根目录运行下列命令，沿用主示例中的 `WORK`、目标模型、草稿模型及已激活的 Python 环境。采集和拟合需要 GPU。

## 准备提示

可直接提供自己的 UTF-8 JSONL，每行包含一个字符串字段 `prompt`。也可以通过 `--dataset` 选择固定公开版本的 Alpaca、CodeAlpaca、Alpaca 中文或 GSM8K，并指定抽样数和随机种子。下载的数据受各数据集的使用条件约束。 [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) · [CodeAlpaca](https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k) · [Alpaca 中文](https://huggingface.co/datasets/shibing624/alpaca-zh) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k)

```bash
EXAMPLE=examples/offline_inference/qwen4exp_dflash2
uv pip install pyarrow
python "$EXAMPLE/draft/calibration_prompts.py" --dataset gsm8k_train --count 128 --output "$WORK/prompts.jsonl"
```

## 采集、拟合和启动

先停止占用该 GPU 的服务，为本次采集选择空目录。目标 checkpoint 应提供 BF16 类型的 `lm_head.weight`。校准工具在采集端保存提示摘要和样本数，在拟合端检查张量形状并写入词表覆盖率等统计量。

```bash
python "$EXAMPLE/draft/prepare_sph4.py" collect \
  --target "$WORK/target" --draft "$WORK/draft" \
  --prompts "$WORK/prompts.jsonl" --dump-dir "$WORK/hidden"
python "$EXAMPLE/draft/prepare_sph4.py" fit \
  --target "$WORK/target" --dump-dir "$WORK/hidden" --rank 128 \
  --output "$WORK/factors/sph4-r128.safetensors"
python "$EXAMPLE/full_stack.py" serve \
  --model "$WORK/target" --drafter "$WORK/draft" \
  --body nvfp4 --head sph4-r128 --factor "$WORK/factors/sph4-r128.safetensors"
```

使用秩 256 时，将拟合命令中的 `--rank` 设为 `256`，选择新的输出文件，并在启动时选择 `--head sph4-r256`。更换目标头或草稿模型后，应重新采集和拟合。
