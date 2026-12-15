#!/bin/bash
# GPU 版 RATE 验证启动脚本（vLLM 主线 / CUDA）
#
# 用法（全部参数走环境变量，都有默认值）：
#   bash gpu_launch.sh                          # 4B 模型，单卡，不剪枝（基线）
#   PRUNE_RATE=0.5 bash gpu_launch.sh           # 0.5 剪枝档
#   PRUNE_RATE=0.2 bash gpu_launch.sh           # 0.2 剪枝档
#   EAGER=1 bash gpu_launch.sh                  # T4 等老卡建议加 enforce-eager
#   MODEL_PATH=/data/models/Qwen3-VL-4B-Instruct PORT=8001 bash gpu_launch.sh
#   TP=2 MAX_LEN=32768 bash gpu_launch.sh       # 大模型/长上下文时
#
# 配套精度评测（另一个窗口，装好 lmms-eval 后）：
#   lmms-eval --model openai_compatible \
#     --model_args model_version=$SERVE_NAME,base_url=http://127.0.0.1:$PORT/v1,api_key=EMPTY,enable_thinking_kwarg=false \
#     --tasks chartqa --limit 8 \
#     --log_samples --output_path ./eval_smoke

MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-VL-4B-Instruct}   # HF 仓库名或本地权重路径
PORT=${PORT:-8000}
SERVE_NAME=${SERVE_NAME:-qwen38}
PRUNE_RATE=${PRUNE_RATE:-0}                           # 0=不剪枝（基线）
TP=${TP:-1}                                           # 张量并行卡数
DTYPE=${DTYPE:-auto}                                  # T4 上 auto 会自动降 float16
MAX_LEN=${MAX_LEN:-16384}
GPU_UTIL=${GPU_UTIL:-0.85}

ARGS=(
  serve "$MODEL_PATH"
  --served-model-name "$SERVE_NAME"
  --port "$PORT"
  --tensor-parallel-size "$TP"
  --dtype "$DTYPE"
  --max-model-len "$MAX_LEN"
  --gpu-memory-utilization "$GPU_UTIL"
)

# 剪枝：方法固定 rate（只剪图像）；PRUNE_RATE=0 即基线
if [ "$PRUNE_RATE" != "0" ]; then
  ARGS+=(--vision-pruning-rate "$PRUNE_RATE" --vision-pruning-method rate)
fi

# 老卡（T4/sm75）建议 EAGER=1 避免 CUDA Graph 兼容问题
if [ "$EAGER" = "1" ]; then
  ARGS+=(--enforce-eager)
fi

# 透传任意额外参数，如 EXTRA="--enforce-eager --disable-log-requests"
if [ -n "$EXTRA" ]; then
  # shellcheck disable=SC2086
  ARGS+=($EXTRA)
fi

echo "启动配置: model=$MODEL_PATH port=$PORT tp=$TP dtype=$DTYPE prune=$PRUNE_RATE eager=$EAGER"
exec vllm "${ARGS[@]}"
