# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Who decides each body field of an inference request. Owners do not grant access.

See `docs/usage/security.md` for headers and for keys inside dict fields.
"""

from enum import StrEnum


class FieldOwner(StrEnum):
    CLIENT = "client"  # Shapes only the request that carries it
    BOUNDED = "bounded"  # A client may ask, the deployment has the final say
    SERVICE = "service"  # Set by a trusted router, gateway or render server


REQUEST_FIELDS: dict[FieldOwner, frozenset[str]] = {
    FieldOwner.CLIENT: frozenset(
        {
            "add_generation_prompt",
            "add_special_tokens",
            "allowed_token_ids",
            "apply_softmax",
            "audio",
            "bad_words",
            "chat_template_kwargs",
            "citation_options",
            "continue_final_message",
            "data",
            "data_1",
            "data_2",
            "dimensions",
            "documents",
            "echo",
            "embed_dtype",
            "embedding_types",
            "enable_response_messages",
            "encoding_format",
            "endianness",
            "file",
            "frequency_penalty",
            "hotwords",
            "ignore_eos",
            "images",
            "include",
            "include_reasoning",
            "include_stop_str_in_output",
            "input",
            "input_type",
            "inputs",
            "instruction",
            "instructions",
            "item_first",
            "items",
            "joint",
            "k",
            "label_token_ids",
            "language",
            "late_chunking_params",
            "length_penalty",
            "logit_bias",
            "logprob_token_ids",
            "logprobs",
            "max_completion_tokens",
            "max_output_tokens",
            "max_tokens",
            "max_tokens_per_doc",
            "max_tokens_per_query",
            "max_tool_calls",
            "messages",
            "min_p",
            "min_tokens",
            "model",
            "n",
            "output_config",
            "output_dimension",
            "p",
            "padding",
            "parallel_tool_calls",
            "presence_penalty",
            "previous_input_messages",
            "prompt",
            "prompt_logprobs",
            "queries",
            "query",
            "questions",
            "read_kwargs",
            "reasoning",
            "reasoning_effort",
            "repetition_detection",
            "repetition_penalty",
            "response_format",
            "return_documents",
            "return_prompt_text",
            "return_token_ids",
            "return_token_strs",
            "return_tokens_as_token_ids",
            "return_weight_versions",
            "routed_experts_prompt_start",
            "safety_mode",
            "seed",
            "skip_special_tokens",
            "spaces_between_special_tokens",
            "state",
            "stop",
            "stop_sequences",
            "stop_token_ids",
            "stream",
            "stream_continuous_usage_stats",
            "stream_include_usage",
            "stream_interval",
            "stream_options",
            "strict_tools",
            "structured_outputs",
            "suffix",
            "system",
            "task",
            "temperature",
            "text",
            "text_1",
            "text_2",
            "texts",
            "thinking",
            "thinking_token_budget",
            "timestamp_granularities",
            "to_language",
            "tokens",
            "tool_choice",
            "tools",
            "top_k",
            "top_logprobs",
            "top_n",
            "top_p",
            "transcript_mode",
            "truncate",
            "truncate_prompt_tokens",
            "truncation",
            "truncation_side",
            "use_activation",
            "use_beam_search",
            "videos",
            # Accepted for compatibility, then ignored or echoed
            "best_of",
            "early_stopping",
            "guided_decoding_backend",
            "metadata",
            "prompt_cache_key",
            "prompt_cache_options",
            "prompt_cache_retention",
            "safety_identifier",
            "service_tier",
            "user",
        }
    ),
    # The comment names what gives the deployment the final say today
    FieldOwner.BOUNDED: frozenset(
        {
            "background",  # VLLM_ENABLE_RESPONSES_API_STORE
            "cache_salt",  # Nothing
            "chat_template",  # --trust-request-chat-template
            "media_io_kwargs",  # --trust-request-mm-kwargs
            "mm_processor_kwargs",  # --trust-request-mm-kwargs
            "previous_response_id",  # VLLM_ENABLE_RESPONSES_API_STORE
            "priority",  # X-Vllm-Priority
            "prompt_embeds",  # --enable-prompt-embeds
            "request_id",  # X-Request-Id
            "session_id",  # Nothing, the body wins over X-Session-ID
            "store",  # VLLM_ENABLE_RESPONSES_API_STORE
            "vllm_xargs",  # Nothing
            "watermarking",  # WatermarkConfig.enforce
        }
    ),
    FieldOwner.SERVICE: frozenset(
        {
            "ec_transfer_params",
            "kv_transfer_params",
            # Render output options, which generation endpoints ignore
            "mm_payload",
            "return_mm_kwargs",
            "return_token_offsets",
            # Only in the generate and derender requests of a disaggregated deployment
            "chat_request",
            "completion_request",
            "content_parts",
            "encode_media_fragment",
            "features",
            "generate_chunk",
            "generate_response",
            "generate_responses",
            "output_mode",
            "parse_context",
            "prompt_token_ids",
            "prompt_tokens",
            "reasoning_ended",
            "reasoning_parser_kwargs",
            "return_prompt_features",
            "sampling_params",
            "stream_state",
            "token_ids",
            "token_offsets",
        }
    ),
}
