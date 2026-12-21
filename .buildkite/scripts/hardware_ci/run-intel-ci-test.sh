#!/bin/bash

set -euo pipefail

test_suite="${1:-}"

if [[ -z "${test_suite}" ]]; then
  echo "Usage: $0 <example|w8a8-fp8-linear|v1|server|quantization|compressed-tensors-fp8|graph>" >&2
  exit 1
fi

case "${test_suite}" in
  example)
    python3 examples/basic/offline_inference/generate.py --model facebook/opt-125m --block-size 64 --enforce-eager
    python3 examples/basic/offline_inference/generate.py --model facebook/opt-125m --block-size 64 -O3 -cc.cudagraph_mode=NONE
    python3 examples/basic/offline_inference/generate.py --model facebook/opt-125m --block-size 64 --enforce-eager -tp 2 --distributed-executor-backend mp
    python3 examples/basic/offline_inference/generate.py --model facebook/opt-125m --block-size 64 --enforce-eager --attention-backend=TRITON_ATTN
    python3 examples/basic/offline_inference/generate.py --model facebook/opt-125m --block-size 64 --enforce-eager --quantization fp8_per_tensor
    python3 examples/basic/offline_inference/generate.py --model facebook/opt-125m --block-size 64 --enforce-eager --kv-cache-dtype fp8
    python3 examples/basic/offline_inference/generate.py --model nvidia/Llama-3.1-8B-Instruct-FP8 --block-size 64 --enforce-eager --quantization modelopt --kv-cache-dtype fp8 --attention-backend TRITON_ATTN --max-model-len 4096
    python3 examples/basic/offline_inference/generate.py --model vllm/Qwen3-4B-Instruct-2507-GPTQ-Int4 --block-size 64 --enforce-eager --max-model-len 8192
    python3 examples/basic/offline_inference/generate.py --model vllm/TinyLlama-1.1B-Chat-v0.3-AWQ --block-size 64 --enforce-eager 
    python3 examples/basic/offline_inference/generate.py --model ibm-research/PowerMoE-3b --block-size 64 --enforce-eager -tp 2
    python3 examples/basic/offline_inference/generate.py --model ibm-research/PowerMoE-3b --block-size 64 --enforce-eager -tp 2 --enable-expert-parallel
    python3 examples/basic/offline_inference/generate.py --model vllm/Qwen3-4B-Instruct-2507-GPTQ-Int4 --max-model-len 8192
    ;;
  w8a8-fp8-linear)
    python3 examples/basic/offline_inference/generate.py --linear-backend xpu --model RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8 --enforce-eager --max-model-len 4096
    python3 examples/basic/offline_inference/generate.py --linear-backend torch --model RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8 --enforce-eager --max-model-len 4096
    python3 examples/basic/offline_inference/generate.py --linear-backend xpu --model neuralmagic/Llama-3.2-1B-Instruct-FP8-dynamic --enforce-eager --max-model-len 4096
    python3 examples/basic/offline_inference/generate.py --linear-backend xpu --model meta-llama/Llama-3.2-1B-Instruct --quantization fp8_per_tensor --enforce-eager --max-model-len 4096
    python3 examples/basic/offline_inference/generate.py --linear-backend torch --model meta-llama/Llama-3.2-1B-Instruct --quantization fp8_per_tensor --enforce-eager --max-model-len 4096
    ;;
  v1)
    # Run the in-process MTP profiler and forced engine death in fresh
    # pytest processes after the sharded suite. Keep the forced kill last.
    profile_test=tests/v1/worker/test_extensible_kv_cache.py::test_adaptive_verification_profiles_against_the_final_cache
    death_test=tests/v1/engine/test_async_llm_shutdown_race.py::test_death_outside_shutdown_is_still_reported
    pytest -v -s \
      tests/v1/core \
      --ignore=tests/v1/core/test_reset_prefix_cache_e2e.py \
      --ignore=tests/v1/core/test_scheduler_e2e.py
    pytest -v -s \
      tests/v1/engine -o faulthandler_timeout=180 \
      --deselect="$death_test" \
      --ignore=tests/v1/engine/test_output_processor.py \
      --ignore=tests/v1/engine/test_core_engine_actor_manager.py \
      --deselect=tests/v1/engine/test_engine_args.py::test_extensible_kv_cache_defaults
    pytest -v -s \
      tests/v1/sample \
      --ignore=tests/v1/sample/test_logprobs.py \
      --ignore=tests/v1/sample/test_logprobs_e2e.py \
      -k "not test_topk_only and not test_topp_only and not test_topk_and_topp"
    pytest -v -s \
      tests/v1/worker \
      --deselect="$profile_test" \
      --ignore=tests/v1/worker/test_gpu_model_runner.py \
      --ignore=tests/v1/worker/test_worker_memory_snapshot.py
    pytest -v -s tests/v1/structured_output
    pytest -v -s tests/v1/test_serial_utils.py
    pytest -v -s tests/v1/e2e/general/test_correctness_sliding_window.py
    pytest -v -s \
      tests/v1/spec_decode \
      --ignore=tests/v1/spec_decode/test_max_len.py \
      --ignore=tests/v1/spec_decode/test_speculators_eagle3.py \
      --ignore=tests/v1/spec_decode/test_acceptance_length.py \
      --ignore=tests/v1/spec_decode/test_speculators_correctness.py \
      --deselect=tests/v1/spec_decode/test_mtp.py::test_glm_mtp_defers_lm_head
    # cpu_test cases assume a CPU platform; upstream runs them on CPU agents.
    pytest -v -s -m 'not cpu_test' \
      tests/v1/kv_connector/unit \
      --ignore=tests/v1/kv_connector/unit/test_multi_connector.py \
      --ignore=tests/v1/kv_connector/unit/test_example_connector.py \
      --ignore=tests/v1/kv_connector/unit/test_lmcache_integration.py \
      --ignore=tests/v1/kv_connector/unit/test_hf3fs_client.py \
      --ignore=tests/v1/kv_connector/unit/test_hf3fs_connector.py \
      --ignore=tests/v1/kv_connector/unit/test_hf3fs_metadata_server.py \
      --ignore=tests/v1/kv_connector/unit/test_offloading_connector.py \
      --ignore=tests/v1/kv_connector/unit/test_nixl_connector_hma.py \
      --deselect=tests/v1/kv_connector/unit/test_nixl_connector.py::test_abort_timeout_on_prefiller[ray]
    if [[ ${BUILDKITE_PARALLEL_JOB:-0} == 0 ]]; then
      for test_id in "$profile_test" "$death_test"; do
        pytest -v -s --num-shards=1 --shard-id=0 \
          -o faulthandler_timeout=120 --timeout=300 --timeout-method=thread "$test_id"
      done
    fi
    ;;
  server)
    pytest -v -s tests/entrypoints/e2e/multimodal/openai/chat_completion/test_audio_in_video.py
    pytest -v -s tests/benchmarks/test_serve_cli.py
    ;;
  quantization)
    pytest -v -s tests/quantization/test_auto_round.py
    pytest -v -s \
      tests/quantization/test_online.py \
      --deselect=tests/quantization/test_online.py::test_online_quantization_loads_real_weights \
      --deselect="tests/quantization/test_online.py::test_online_quantization[False-requantization_mxfp8_ptcp_fp8]"
    ;;
  compressed-tensors-fp8)
    pytest -v -s tests/quantization/test_compressed_tensors.py::test_compressed_tensors_fp8
    ;;
  graph)
    python3 examples/basic/offline_inference/generate.py --model Qwen/Qwen3-0.6B
    python3 examples/basic/offline_inference/generate.py --model Qwen/Qwen3-0.6B --kv-cache-dtype fp8
    python3 examples/basic/offline_inference/generate.py --model INCModel/Qwen3-30B-A3B-Instruct-2507-MXFP4-CT-AutoRound --max-model-len 4096
    ;;
  *)
    echo "Unknown Intel test suite: ${test_suite}" >&2
    exit 1
    ;;
esac
