# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import math
from abc import ABC
from collections.abc import AsyncGenerator, Mapping

import numpy as np

from vllm import CompletionOutput, RequestOutput
from vllm.engine.protocol import EngineClient
from vllm.inputs import EngineInput
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.renderers import BaseRenderer
from vllm.sampling_params import BeamSearchParams, SamplingParams
from vllm.utils import random_uuid
from vllm.utils.async_utils import collect_from_async_generator

from .utils import (
    BeamSearchSequence,
    create_sort_beams_key_function,
    get_beam_search_eos_token_ids,
)

logger = init_logger(__name__)


class BeamSearchOnlineMixin(ABC):
    """online serving for beam search."""

    renderer: BaseRenderer
    engine_client: EngineClient

    async def beam_search(
        self,
        prompt: EngineInput,
        request_id: str,
        params: BeamSearchParams,
        lora_request: LoRARequest | None = None,
        trace_headers: Mapping[str, str] | None = None,
        session_id: str | None = None,
        priority: int = 0,
        data_parallel_rank: int | None = None,
    ) -> AsyncGenerator[RequestOutput, None]:
        beam_width = params.beam_width
        max_tokens = params.max_tokens
        ignore_eos = params.ignore_eos
        temperature = params.temperature
        length_penalty = params.length_penalty
        include_stop_str_in_output = params.include_stop_str_in_output
        watermarking = self.engine_client.input_processor.resolve_watermarking(params)

        tokenizer = self.renderer.get_tokenizer()

        if prompt["type"] == "embeds":
            raise NotImplementedError("Embedding prompt not supported for beam search")

        # Extract prompt tokens and text based on model type
        decoder_prompt = (
            prompt if prompt["type"] != "enc_dec" else prompt["decoder_prompt"]
        )
        prompt_text = decoder_prompt.get("prompt")
        prompt_token_ids = decoder_prompt["prompt_token_ids"]

        tokenized_length = len(prompt_token_ids)

        logprobs_num = 2 * beam_width
        sampling_params = SamplingParams(
            logprobs=logprobs_num,
            max_tokens=1,
            temperature=temperature,
            watermarking=watermarking,
            detokenize=False,
            # When watermarking, mark the beam-so-far as generated context.
            _watermark_context_start=(tokenized_length if watermarking else None),
        )
        params.configure_logprobs(
            sampling_params, self.engine_client.input_processor.vllm_config
        )
        allowed = set(params.allowed_token_ids) if params.allowed_token_ids else None
        eos_token_ids = get_beam_search_eos_token_ids(
            self.engine_client.input_processor.generation_config_fields,
            tokenizer.eos_token_id,
        )
        sort_beams_key = create_sort_beams_key_function(length_penalty)
        all_beams = [
            BeamSearchSequence(
                orig_prompt=prompt,
                tokens=prompt_token_ids,
                cum_logprob=0,
                logprobs=[],
                lora_request=lora_request,
            )
        ]
        completed = []

        for _ in range(max_tokens):
            tasks = []
            request_id_batch = f"{request_id}-{random_uuid()}"

            for i, beam in enumerate(all_beams):
                prompt_item = beam.get_prompt()
                lora_request_item = beam.lora_request
                request_id_item = f"{request_id_batch}-beam-{i}"
                task = asyncio.create_task(
                    collect_from_async_generator(
                        self.engine_client.generate(
                            prompt_item,
                            sampling_params,
                            request_id_item,
                            lora_request=lora_request_item,
                            trace_headers=trace_headers,
                            session_id=session_id,
                            priority=priority,
                            data_parallel_rank=data_parallel_rank,
                        )
                    )
                )
                tasks.append(task)

            try:
                output = [x[0] for x in await asyncio.gather(*tasks)]
            except BaseException:
                # gather does not cancel siblings when one candidate fails.
                # Wait for their cleanup so engine requests are aborted too.
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise

            for result in output:
                # check for error finish reason and abort beam search
                if result.outputs[0].finish_reason == "error":
                    # yield error output and terminate beam search
                    yield RequestOutput(
                        request_id=request_id,
                        prompt=prompt_text,
                        outputs=[
                            CompletionOutput(
                                index=0,
                                text="",
                                token_ids=[],
                                cumulative_logprob=None,
                                logprobs=None,
                                finish_reason="error",
                            )
                        ],
                        finished=True,
                        prompt_token_ids=prompt_token_ids,
                        prompt_logprobs=None,
                    )
                    return

            if any(result.outputs[0].finish_reason == "abort" for result in output):
                for beam in all_beams:
                    beam.finish_reason = "abort"
                break

            candidates = []
            for i, result in enumerate(output):
                current_beam = all_beams[i]

                if result.outputs[0].logprobs is not None:
                    logprobs = result.outputs[0].logprobs[0]
                    if allowed is not None:
                        logprobs = {
                            token: score
                            for token, score in sorted(
                                logprobs.items(),
                                key=lambda item: item[1].logprob,
                                reverse=True,
                            )
                            if token in allowed and math.isfinite(score.logprob)
                        }
                        for score in logprobs.values():
                            score.rank = None
                    for token_id, logprob_obj in logprobs.items():
                        candidate_logprob = (
                            current_beam.cum_logprob + logprob_obj.logprob
                        )
                        if token_id in eos_token_ids and not ignore_eos:
                            completed.append(
                                BeamSearchSequence(
                                    orig_prompt=prompt,
                                    tokens=current_beam.tokens + [token_id]
                                    if include_stop_str_in_output
                                    else current_beam.tokens,
                                    logprobs=current_beam.logprobs + [logprobs],
                                    cum_logprob=candidate_logprob,
                                    finish_reason="stop",
                                    stop_reason=token_id,
                                )
                            )
                        else:
                            candidates.append(
                                (
                                    candidate_logprob,
                                    int(token_id),
                                    current_beam,
                                    logprobs,
                                )
                            )

            # Processing non-EOS tokens
            candidate_logprobs = np.fromiter(
                (candidate[0] for candidate in candidates),
                dtype=np.float64,
                count=len(candidates),
            )
            if len(candidates) <= beam_width:
                topn_idx = np.argsort(-candidate_logprobs)
            else:
                topn_idx = np.argpartition(
                    -candidate_logprobs,
                    beam_width - 1,
                )[:beam_width]
                topn_idx = topn_idx[np.argsort(-candidate_logprobs[topn_idx])]

            new_beams = []
            for idx in topn_idx:
                cum_logprob, token_id, current_beam, logprobs = candidates[int(idx)]
                new_beams.append(
                    BeamSearchSequence(
                        orig_prompt=prompt,
                        tokens=current_beam.tokens + [token_id],
                        logprobs=current_beam.logprobs + [logprobs],
                        lora_request=current_beam.lora_request,
                        cum_logprob=cum_logprob,
                    )
                )

            # Finished hypotheses never change score. Keep only the ones that
            # could still be returned, preserving insertion order on ties.
            if len(completed) > beam_width:
                completed = sorted(completed, key=sort_beams_key, reverse=True)[
                    :beam_width
                ]
            all_beams = new_beams
            if not all_beams:
                break

        completed.extend(all_beams)
        sorted_completed = sorted(completed, key=sort_beams_key, reverse=True)
        best_beams = sorted_completed[:beam_width]

        for beam in best_beams:
            if beam.tokens[-1] in eos_token_ids and not ignore_eos:
                # Skip the eos token in the text.
                tokens = beam.tokens[tokenized_length:-1]
            else:
                tokens = beam.tokens[tokenized_length:]
            beam.text = tokenizer.decode(
                tokens, skip_special_tokens=params.skip_special_tokens
            )

        if watermarking:
            self._log_watermarking_report(
                request_id=request_id,
                best_beams=best_beams,
                tokenized_length=tokenized_length,
            )

        yield RequestOutput(
            request_id=request_id,
            prompt=prompt_text,
            outputs=[
                CompletionOutput(
                    text=beam.text,
                    cumulative_logprob=beam.cum_logprob,
                    token_ids=beam.tokens[tokenized_length:],
                    index=i,
                    logprobs=beam.logprobs,
                    finish_reason=beam.finish_reason
                    if beam.finish_reason is not None
                    else "length",
                    stop_reason=beam.stop_reason,
                )
                for (i, beam) in enumerate(best_beams)
            ],
            finished=True,
            prompt_token_ids=prompt_token_ids,
            prompt_logprobs=None,
        )

    def _log_watermarking_report(
        self,
        request_id: str,
        best_beams: list[BeamSearchSequence],
        tokenized_length: int,
    ) -> None:
        """Log the beam search settings and detection results for its winners."""
        from vllm.v1.watermarking.sbw import SBWWatermarkDetector

        config = self.engine_client.input_processor.vllm_config
        watermark_config = config.watermark_config
        assert watermark_config is not None and watermark_config.algorithm == "sbw"

        detector = SBWWatermarkDetector(
            key=watermark_config.key,
            context_width=watermark_config.context_width,
            scheme=watermark_config.sbw_scheme,
            gamma=watermark_config.sbw_gamma,
            deduplicate_contexts=watermark_config.deduplicate_contexts != "none",
        )
        flagged = 0
        z_scores: list[float] = []
        gamma = detector.gamma
        for beam in best_beams:
            detection = detector.detect(beam.tokens[tokenized_length:])
            flagged += detection.is_watermarked
            if detection.num_scored_tokens > 0:
                t = detection.num_scored_tokens
                expected = t * gamma
                std = (t * gamma * (1 - gamma)) ** 0.5
                z_scores.append((detection.score - expected) / std)

        mean_z = (
            f"mean z {sum(z_scores) / len(z_scores):+.2f}"
            if z_scores
            else "no scored tokens"
        )
        logger.info(
            "Watermarking report for %s: frontend=python "
            "logprobs_mode=%s watermarking=enabled scheme=%s "
            "winners detected %d/%d (%s)",
            request_id,
            config.model_config.logprobs_mode,
            watermark_config.algorithm,
            flagged,
            len(best_beams),
            mean_z,
        )
