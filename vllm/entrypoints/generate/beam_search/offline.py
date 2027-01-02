# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
import math
from collections.abc import Iterable, Sequence
from copy import copy
from operator import itemgetter

import torch
from tqdm import tqdm

from vllm import CompletionOutput, RequestOutput, TextPrompt, TokensPrompt
from vllm.entrypoints.common.offline import OfflineInferenceMixin
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import (
    BeamSearchParams,
    RequestOutputKind,
    SamplingParams,
    StructuredOutputsParams,
)
from vllm.tokenizers import TokenizerLike
from vllm.v1.structured_output.backend_types import StructuredOutputBackend
from vllm.v1.structured_output.request import get_structured_output_key
from vllm.v1.structured_output.utils import allocate_token_bitmask

from .utils import (
    BeamSearchInstance,
    BeamSearchOutput,
    BeamSearchRequest,
    BeamSearchSequence,
    create_sort_beams_key_function,
    get_beam_search_eos_token_ids,
    get_beam_search_score,
)

logger = init_logger(__name__)

# Engine-side cap on `SamplingParams.allowed_token_ids`; keep in sync with
# MAX_NUM_ALLOWED_TOKEN_IDS in vllm/v1/worker/gpu/sample/logit_bias.py.
_MAX_NUM_ALLOWED_TOKEN_IDS = 1024

# A beam that branches waits for the steps already in flight, so keeping the
# other beams running only pays off when several prompts share each step.
_MIN_PROMPTS_TO_KEEP_RUNNING = 4


_bitmask_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _bitmask_to_token_ids(bitmask_row: torch.Tensor, vocab_size: int) -> list[int]:
    """Convert a packed int32 bitmask row to a list of allowed token IDs."""
    if vocab_size not in _bitmask_cache:
        indices = torch.arange(vocab_size)
        _bitmask_cache[vocab_size] = (
            indices,
            indices >> 5,  # i // 32
            indices & 31,  # i % 32
        )
    indices, word_indices, bit_indices = _bitmask_cache[vocab_size]
    mask = ((bitmask_row[word_indices] >> bit_indices) & 1).bool()
    return indices[mask].tolist()


class BeamSearchOfflineMixin(OfflineInferenceMixin):
    """Offline inference for beam search."""

    def beam_search(
        self,
        prompts: list[TokensPrompt | TextPrompt],
        params: BeamSearchParams,
        lora_request: list[LoRARequest] | LoRARequest | None = None,
        use_tqdm: bool = False,
        concurrency_limit: int | None = None,
        priority: int | Sequence[int] | None = None,
    ) -> list[BeamSearchOutput]:
        """Generate sequences using beam search.

        Args:
            prompts: A list of prompts. Each prompt can be a string or a list
                of token IDs.
            params: The beam search parameters.
            lora_request: LoRA request to use for generation, if any.
            use_tqdm: Whether to use tqdm to display the progress bar.
            concurrency_limit: The maximum number of concurrent requests.
                If None, the number of concurrent requests is unlimited.
            priority: Scheduling priority, either shared or one per prompt.
                Lower values have higher priority. Defaults to 0.

        """
        # TODO: how does beam search work together with length penalty,
        # frequency, penalty, and stopping criteria, etc.?
        beam_width = params.beam_width
        max_tokens = params.max_tokens
        temperature = params.temperature
        ignore_eos = params.ignore_eos
        length_penalty = params.length_penalty
        self.llm_engine.input_processor.resolve_watermarking(params)

        tokenizer = self.renderer.get_tokenizer()

        engine_inputs = self._preprocess_cmpl(prompts)
        lora_requests = self._lora_request_to_seq(lora_request, len(engine_inputs))
        priorities = self._priority_to_seq(priority, len(engine_inputs))

        if use_tqdm and concurrency_limit is not None:
            logger.warning(
                "Progress bar is not supported when using concurrency_limit. "
                "Disabling progress bar."
            )
            use_tqdm = False

        if concurrency_limit is None:
            concurrency_limit = len(engine_inputs)

        structured_output_backend: StructuredOutputBackend | None = None
        structured_output_key = None
        structured_output_bitmask = None

        # generate 2 * beam_width candidates at each step
        # following the huggingface transformers implementation
        # at https://github.com/huggingface/transformers/blob/e15687fffe5c9d20598a19aeab721ae0a7580f8a/src/transformers/generation/beam_search.py#L534
        base_sampling_params = SamplingParams(
            logprobs=2 * beam_width,
            max_tokens=1,
            temperature=temperature,
            watermarking=False,
            detokenize=False,
            ignore_eos=ignore_eos,
            output_kind=RequestOutputKind.DELTA,
            skip_clone=True,  # Internal beam search, safe to skip clone
        )
        params.configure_logprobs(
            base_sampling_params, self.llm_engine.input_processor.vllm_config
        )
        if params.structured_outputs is not None:
            (
                structured_output_backend,
                structured_output_key,
                structured_output_bitmask,
            ) = self._init_beam_search_structured_output(
                params.structured_outputs, tokenizer
            )

        eos_token_ids = get_beam_search_eos_token_ids(
            self.llm_engine.input_processor.generation_config_fields,
            tokenizer.eos_token_id,
        )
        sort_beams_key = create_sort_beams_key_function(length_penalty)
        instances: list[BeamSearchInstance] = []

        # Running requests hold their slots, so beams waiting for one would
        # stall the search.
        vllm_config = self.llm_engine.input_processor.vllm_config
        scheduler_config = vllm_config.scheduler_config
        num_prompts = min(concurrency_limit, len(engine_inputs))
        keep_running = (
            params.structured_outputs is None
            and vllm_config.speculative_config is None
            and scheduler_config.stream_interval == 1
            and num_prompts >= _MIN_PROMPTS_TO_KEEP_RUNNING
            and num_prompts * beam_width
            <= (scheduler_config.max_num_active_seqs or scheduler_config.max_num_seqs)
        )

        for lora_req, prompt, prompt_priority in zip(
            lora_requests, engine_inputs, priorities
        ):
            if prompt["type"] == "embeds":
                raise NotImplementedError(
                    "Embedding prompt not supported for beam search"
                )

            instances.append(
                BeamSearchInstance(
                    prompt,
                    lora_request=lora_req,
                    logprobs=None,
                    priority=prompt_priority,
                ),
            )

        try:
            for prompt_start in range(0, len(instances), concurrency_limit):
                instances_batch = instances[
                    prompt_start : prompt_start + concurrency_limit
                ]

                token_iter = range(max_tokens)
                if use_tqdm:
                    token_iter = tqdm(
                        token_iter,
                        desc="Beam search",
                        unit="token",
                        unit_scale=False,
                    )
                    logger.warning(
                        "The progress bar shows the upper bound on token "
                        "steps and may finish early due to stopping "
                        "conditions. It does not reflect instance-level "
                        "progress."
                    )
                for num_generated in token_iter:
                    if keep_running:
                        base_sampling_params = copy(base_sampling_params)
                        base_sampling_params.max_tokens = max_tokens - num_generated
                    should_stop = self._beam_search_step(
                        instances_batch=instances_batch,
                        base_sampling_params=base_sampling_params,
                        eos_token_ids=eos_token_ids,
                        ignore_eos=ignore_eos,
                        beam_width=beam_width,
                        length_penalty=length_penalty,
                        structured_output_backend=structured_output_backend,
                        structured_output_key=structured_output_key,
                        structured_output_bitmask=structured_output_bitmask,
                    )
                    # Finished hypotheses keep their scores. Only the best
                    # beam_width per prompt can appear in the final output.
                    for instance in instances_batch:
                        if len(instance.completed) > beam_width:
                            instance.completed.sort(key=sort_beams_key, reverse=True)
                            del instance.completed[beam_width:]
                    if should_stop:
                        break
        finally:
            self._abort_beams(beam for instance in instances for beam in instance.beams)
            if structured_output_backend is not None:
                structured_output_backend.destroy()

        outputs = []
        for instance in instances:
            instance.completed.extend(instance.beams)
            sorted_completed = sorted(
                instance.completed, key=sort_beams_key, reverse=True
            )
            best_beams = sorted_completed[:beam_width]

            for beam in best_beams:
                beam.text = tokenizer.decode(
                    beam.tokens, skip_special_tokens=params.skip_special_tokens
                )

            outputs.append(BeamSearchOutput(sequences=best_beams))

        return outputs

    def _beam_search_step(
        self,
        instances_batch: list[BeamSearchInstance],
        base_sampling_params: SamplingParams,
        eos_token_ids: set[int],
        ignore_eos: bool,
        beam_width: int,
        length_penalty: float,
        structured_output_backend: StructuredOutputBackend | None,
        structured_output_key: tuple | None,
        structured_output_bitmask: torch.Tensor | None,
    ) -> bool:
        """Run one token step of beam search across a batch of instances.

        Returns True if all beams are exhausted and search should stop.
        """
        all_beams: list[BeamSearchSequence] = list(
            itertools.chain.from_iterable(
                instance.beams for instance in instances_batch
            )
        )
        priorities = [
            instance.priority for instance in instances_batch for _ in instance.beams
        ]
        pos = [0] + list(
            itertools.accumulate(len(instance.beams) for instance in instances_batch)
        )
        instance_start_and_end: list[tuple[int, int]] = list(zip(pos[:-1], pos[1:]))

        if len(all_beams) == 0:
            return True

        if structured_output_backend is not None:
            assert (
                structured_output_key is not None
                and structured_output_bitmask is not None
            )
            beam_entries = self._build_beam_sampling_params(
                all_beams,
                base_sampling_params,
                structured_output_backend,
                structured_output_key,
                structured_output_bitmask,
            )
            active_indices = [
                i for i, entry in enumerate(beam_entries) if entry is not None
            ]
            for i, entry in enumerate(beam_entries):
                if entry is None:
                    beam = all_beams[i]
                    assert beam.orig_prompt["type"] != "enc_dec"
                    prompt_len = len(beam.orig_prompt["prompt_token_ids"])
                    if len(beam.tokens) > prompt_len:
                        for (s, e), inst in zip(
                            instance_start_and_end,
                            instances_batch,
                        ):
                            if s <= i < e:
                                inst.completed.append(beam)
                                break

            if not active_indices:
                return True

            active_beams = [all_beams[i] for i in active_indices]
            active_params: Sequence[SamplingParams | PoolingParams] = [
                beam_entries[i][0]  # type: ignore[index]
                for i in active_indices
            ]
        else:
            active_indices = list(range(len(all_beams)))
            active_beams = all_beams
            active_params = self._params_to_seq(  # type: ignore[assignment]
                base_sampling_params, len(all_beams)
            )

        active_output = self._run_beams(
            active_beams, active_params, [priorities[i] for i in active_indices]
        )

        output: list[CompletionOutput | None] = [None] * len(all_beams)
        for idx, active_idx in enumerate(active_indices):
            output[active_idx] = active_output[idx]

        # Logprobs are computed from raw logits before
        # allowed_token_ids masking, so they may contain
        # tokens outside the grammar's allowed set. This filtering is also
        # the only grammar enforcement for beams whose allowed set exceeds
        # the engine-side allowed_token_ids cap.
        request_allowed = (
            set(base_sampling_params.logprob_token_ids)
            if base_sampling_params.logprob_token_ids is not None
            else None
        )
        allowed_sets: list[set[int] | None] = [request_allowed] * len(all_beams)
        if structured_output_backend is not None:
            for i, entry in enumerate(beam_entries):
                if entry is not None:
                    allowed_sets[i] = set(entry[1])

        for (start, end), instance in zip(instance_start_and_end, instances_batch):
            instance_output = output[start:end]
            if any(
                result is not None and result.finish_reason == "abort"
                for result in instance_output
            ):
                for beam, result in zip(all_beams[start:end], instance_output):
                    if result is not None:
                        beam.finish_reason = "abort"
                        instance.completed.append(beam)
                instance.beams = []
                continue

            candidates = []
            for i in range(start, end):
                current_beam = all_beams[i]
                result = output[i]

                if result is None:
                    continue

                if result.logprobs is not None:
                    logprobs = result.logprobs[0]
                    if request_allowed is not None:
                        logprobs = {
                            token: score
                            for token, score in sorted(
                                logprobs.items(),
                                key=lambda item: item[1].logprob,
                                reverse=True,
                            )
                            if token in request_allowed and math.isfinite(score.logprob)
                        }
                        for score in logprobs.values():
                            score.rank = None
                    allowed = allowed_sets[i]
                    for token_id, logprob_obj in logprobs.items():
                        if allowed is not None and token_id not in allowed:
                            continue
                        if token_id in eos_token_ids and not ignore_eos:
                            instance.completed.append(
                                current_beam.append_token(token_id, logprobs)
                            )
                        else:
                            score = get_beam_search_score(
                                len(current_beam.logprobs) + 1,
                                current_beam.cum_logprob + logprob_obj.logprob,
                                length_penalty,
                            )
                            request = (
                                current_beam.request
                                if token_id == result.token_ids[0]
                                else None
                            )
                            candidates.append(
                                (score, current_beam, token_id, logprobs, request)
                            )

            # Copy token and logprob histories only for beams that survive pruning.
            candidates.sort(key=itemgetter(0), reverse=True)
            instance.beams = []
            for _, parent, token_id, logprobs, request in candidates[:beam_width]:
                beam = parent.append_token(token_id, logprobs)
                if len(beam.tokens) >= self.model_config.max_model_len:
                    beam.finish_reason = "length"
                    instance.completed.append(beam)
                else:
                    beam.request = request
                    if request is not None:
                        parent.request = None
                    instance.beams.append(beam)

        self._abort_beams(all_beams)
        return False

    def _run_beams(
        self,
        beams: Sequence[BeamSearchSequence],
        params: Sequence[SamplingParams | PoolingParams],
        priorities: Sequence[int],
    ) -> list[CompletionOutput]:
        """Get each beam's next token, submitting beams without a request."""
        requests: dict[str, BeamSearchRequest] = {}
        for beam, beam_params, priority in zip(beams, params, priorities):
            if beam.request is None:
                prompt = beam.get_prompt()
                request_id = str(next(self.request_counter))
                self.llm_engine.add_request(
                    request_id,
                    prompt,
                    beam_params,
                    lora_request=self._resolve_mm_lora(prompt, beam.lora_request),
                    priority=priority,
                )
                beam.request = BeamSearchRequest(request_id)
            requests[beam.request.request_id] = beam.request

        while not all(request.outputs for request in requests.values()):
            for step_output in self.llm_engine.step():
                assert isinstance(step_output, RequestOutput)
                requests[step_output.request_id].outputs.extend(step_output.outputs)

        outputs = []
        for beam in beams:
            assert beam.request is not None
            output = beam.request.outputs.popleft()
            if output.finish_reason is not None:
                beam.request = None
            outputs.append(output)
        return outputs

    def _abort_beams(self, beams: Iterable[BeamSearchSequence]) -> None:
        """Abort the requests that no surviving beam follows."""
        self.llm_engine.abort_request(
            [beam.request.request_id for beam in beams if beam.request is not None]
        )

    def _init_beam_search_structured_output(
        self,
        structured_outputs: StructuredOutputsParams,
        tokenizer: TokenizerLike,
    ) -> tuple[StructuredOutputBackend, tuple, torch.Tensor]:
        """Initialize the structured output backend for beam search."""
        vllm_config = self.llm_engine.vllm_config
        so_config = vllm_config.structured_outputs_config
        if so_config is None:
            raise ValueError(
                "structured_outputs_config is required for beam search "
                "with structured outputs"
            )

        # Resolve the backend name from engine config if not already set.
        if not structured_outputs._backend:
            structured_outputs._backend = so_config.backend

        backend_name = structured_outputs._backend
        vocab_size = self.model_config.get_vocab_size()

        backend: StructuredOutputBackend
        if backend_name == "xgrammar":
            from vllm.v1.structured_output.backend_xgrammar import (
                XgrammarBackend,
            )

            backend = XgrammarBackend(
                vllm_config=vllm_config,
                tokenizer=tokenizer,
                vocab_size=vocab_size,
            )
        elif backend_name == "guidance":
            from vllm.v1.structured_output.backend_guidance import (
                GuidanceBackend,
            )

            backend = GuidanceBackend(
                vllm_config=vllm_config,
                tokenizer=tokenizer,
                vocab_size=vocab_size,
            )
        elif backend_name == "outlines":
            from vllm.v1.structured_output.backend_outlines import (
                OutlinesBackend,
            )

            backend = OutlinesBackend(
                vllm_config=vllm_config,
                tokenizer=tokenizer,
                vocab_size=vocab_size,
            )
        else:
            raise ValueError(f"Unsupported structured output backend: {backend_name}")

        structured_output_key = get_structured_output_key(structured_outputs)
        bitmask = allocate_token_bitmask(1, vocab_size)

        return backend, structured_output_key, bitmask

    def _build_beam_sampling_params(
        self,
        beams: list[BeamSearchSequence],
        base_params: SamplingParams,
        backend: StructuredOutputBackend,
        structured_output_key: tuple,
        bitmask: torch.Tensor,
    ) -> list[tuple[SamplingParams, list[int]] | None]:
        """Build per-beam SamplingParams and allowed token IDs from grammar.

        Returns None for beams where the grammar has terminated.
        """
        vocab_size = self.model_config.get_vocab_size()
        request_type, grammar_spec = structured_output_key
        result: list[tuple[SamplingParams, list[int]] | None] = []

        for beam in beams:
            # Fresh grammar per beam, replaying generated tokens.
            # Backends don't support cloning grammar state, so
            # replay is needed to reconstruct the FSM position.
            grammar = backend.compile_grammar(request_type, grammar_spec)
            assert beam.orig_prompt["type"] != "enc_dec"
            prompt_len = len(beam.orig_prompt["prompt_token_ids"])
            generated_tokens = beam.tokens[prompt_len:]

            if generated_tokens:
                grammar.accept_tokens("beam", generated_tokens)

            if grammar.is_terminated():
                result.append(None)
                continue

            grammar.fill_bitmask(bitmask, 0)
            allowed_ids = _bitmask_to_token_ids(bitmask[0], vocab_size)

            if not allowed_ids:
                result.append(None)
                continue

            # The engine caps the size of allowed_token_ids. While the
            # grammar still allows more tokens than the cap (e.g. inside
            # free-form strings), skip the engine-side constraint and rely
            # on the logprobs filtering in _beam_search_step instead.
            beam_params = SamplingParams(
                logprobs=base_params.logprobs,
                max_tokens=1,
                temperature=base_params.temperature,
                watermarking=base_params.watermarking,
                detokenize=False,
                allowed_token_ids=(
                    allowed_ids
                    if len(allowed_ids) <= _MAX_NUM_ALLOWED_TOKEN_IDS
                    else None
                ),
                skip_clone=True,
            )
            result.append((beam_params, allowed_ids))

        return result
