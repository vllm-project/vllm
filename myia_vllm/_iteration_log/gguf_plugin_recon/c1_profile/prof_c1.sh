#!/bin/bash
# Host-side (Git Bash). Torch-profiles ONE single-stream decode request on vLLM + the
# GGUF plugin stage, GPU 2 only, to explain the c1 gap against llama.cpp.
# Usage: prof_c1.sh <variant> <kernel_mode|default> <label> [extra serve args...]
# Needs a GPU 2 window from CoursIA-2 (co-tenant tts-qwen stays untouched).
v=$1; mode=$2; label=$3; shift 3
B=/d/vllm/.tmp/gguf/build
QW=/hf/hub/models--Qwen--Qwen2.5-1.5B-Instruct-GGUF/snapshots/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf
QWT=Qwen/Qwen2.5-1.5B-Instruct
c=gguf-prof-$label
out=$B/prof/c1_$label
mkdir -p "$out"
echo "== prof $label ($v/$mode) start $(date -u +%H:%M:%SZ) gpu2=[$(nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader)]"
MSYS_NO_PATHCONV=1 docker run -d --name $c --network gguf-bench --gpus device=2 \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e CUDA_VISIBLE_DEVICES=2 --shm-size 4g \
  -v D:/vllm/.tmp/gguf/build:/build -v D:/vllm/.tmp/gguf/hf:/hf \
  --entrypoint /bin/bash vllm-openai-v0340-fsadmit:v1 /build/serve_vllm.sh $v $mode \
  --model "$QW" --tokenizer "$QWT" --served-model-name m --port 8000 \
  --gpu-memory-utilization 0.30 --max-model-len 4096 --max-num-seqs 16 \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"/build/prof/c1_$label\",\"torch_profiler_with_stack\":false,\"torch_profiler_use_gzip\":false}" \
  "$@" > /dev/null
for i in $(seq 1 120); do
  docker exec $c python3 -c "import urllib.request as u; print(u.urlopen('http://127.0.0.1:8000/health', timeout=2).status)" 2>/dev/null | grep -q 200 && break
  docker ps --format '{{.Names}}' | grep -qx $c || { echo "server exited"; break; }
  sleep 5
done
docker logs $c > "$out/server.log" 2>&1
if docker ps --format '{{.Names}}' | grep -qx $c; then
  MSYS_NO_PATHCONV=1 docker exec $c python3 -I /build/prof_c1_client.py http://127.0.0.1:8000 > "$out/client.log" 2>&1
  cat "$out/client.log"
  sleep 20   # trace flush
  docker logs $c > "$out/server.log" 2>&1
else
  echo "SERVER DIED: see $out/server.log"
fi
docker rm -f $c > /dev/null 2>&1
sleep 12
echo "== prof $label end $(date -u +%H:%M:%SZ) gpu2=[$(nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader)]"
ls -la "$out"
