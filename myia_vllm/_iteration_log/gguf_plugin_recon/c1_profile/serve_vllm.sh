#!/bin/bash
# Runs INSIDE vllm-openai-v0340-fsadmit:v1 on GPU 2 (guard on the docker run line).
# Usage: serve_vllm.sh <variant> <kernel_mode|default> <vllm serve args...>
# Registers /build/<variant> as the vllm.general_plugins "gguf" entry point
# without rebuilding it (the extension was built in place by build_all.sh).
v=$1; mode=$2; shift 2
[ "$mode" != default ] && export VLLM_GGUF_CUDA_KERNEL=$mode
SP=/usr/local/lib/python3.12/dist-packages
DI=$SP/vllm_gguf_plugin_local-0.0.dist-info
mkdir -p $DI
printf 'Metadata-Version: 2.1\nName: vllm-gguf-plugin-local\nVersion: 0.0\n' > $DI/METADATA
printf '[vllm.general_plugins]\ngguf = vllm_gguf_plugin:register\n' > $DI/entry_points.txt
echo /build/$v > $SP/vllm_gguf_plugin_local.pth
export HF_HOME=/hf HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
echo "== serve $v mode=$mode commit=$(cat /build/$v/.source_commit) $(date -u +%H:%M:%SZ)"
python3.12 -c "import vllm_gguf_plugin as p, vllm_gguf_plugin._C_gguf as m; print('plugin', p.__file__, m.__file__)"
exec vllm serve "$@"
