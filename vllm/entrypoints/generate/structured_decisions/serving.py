# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any, cast

from fastapi import Request

from vllm.entrypoints.openai.decisions.question_types import (
    Question,
    QuestionType,
    StructuredDecisionError,
    build_question,
)
from vllm.entrypoints.openai.decisions.serving import BaseServingDecisions
from vllm.entrypoints.openai.decisions.strategies import (
    DecisionLimits,
    NextTokenStrategy,
    state_text,
)
from vllm.entrypoints.serve.engine.protocol import ErrorResponse

from .box_contract import BOX_MAX_QUESTIONS, BoxOutputError, BoxQuestion
from .box_generation import generate_boxes
from .protocol import (
    DecisionUsage,
    JointCanvas,
    JointDiagnostics,
    QuestionDiagnostics,
    StructuredDecisionRequest,
    StructuredDecisionResponse,
)


def parse_questions(
    request: StructuredDecisionRequest,
    limits: DecisionLimits,
    question_types: Mapping[str, QuestionType] | None = None,
) -> list[Question | BoxQuestion]:
    if not request.questions:
        raise StructuredDecisionError("questions: needs at least one question")
    if len(request.questions) > limits.max_questions:
        raise StructuredDecisionError(
            f"questions: at most {limits.max_questions} for this model"
        )
    questions: list[Question | BoxQuestion] = []
    for qid, spec in request.questions.items():
        if spec.model_extra:
            raise StructuredDecisionError(
                f"question {qid!r}: unknown field(s) {sorted(spec.model_extra)}"
            )
        if spec.type == "box":
            questions.append(BoxQuestion.parse(qid, spec.instructions, spec.criteria))
            continue
        max_options = limits.max_options
        if spec.type == "score" and limits.max_score_levels is not None:
            max_options = min(max_options, limits.max_score_levels)
        questions.append(
            build_question(
                qid,
                spec.type,
                spec.instructions,
                spec.criteria,
                max_options,
                labeled=limits.labeled,
                question_types=question_types,
            )
        )
    return questions


class ServingStructuredDecisions(BaseServingDecisions):
    def _media(self, request: StructuredDecisionRequest) -> dict[str, list[str]]:
        urls = {
            "image": request.images,
            "audio": request.audio,
            "video": request.videos,
        }
        media = {modality: items for modality, items in urls.items() if items}
        if unsupported := media.keys() - self.strategy.modalities:
            names = ", ".join(sorted(unsupported))
            raise StructuredDecisionError(f"this model does not take {names} inputs")
        return media

    async def create_decision(
        self,
        request: StructuredDecisionRequest,
        raw_request: Request | None = None,
    ) -> StructuredDecisionResponse | ErrorResponse:
        if (error := await self._check_model(request)) is not None:  # type: ignore[arg-type]
            return error
        renderer = self.strategy.context.online_renderer
        if (
            error := renderer.validate_chat_template(
                request_chat_template=None,
                chat_template_kwargs=request.chat_template_kwargs,
            )
        ) is not None:
            return error
        engine_client = self.strategy.context.engine_client
        if engine_client.errored:
            raise engine_client.dead_error

        base_id = self._base_request_id(raw_request, default=request.request_id)
        request_id = f"decision-{base_id}"
        try:
            parsed = parse_questions(request, self.limits, self.strategy.question_types)
            read_kwargs = self._read_kwargs(request.read_kwargs)
            questions = [q for q in parsed if isinstance(q, Question)]
            boxes = [q for q in parsed if isinstance(q, BoxQuestion)]
            if boxes:
                if request.joint or len(request.images or ()) != 1:
                    raise StructuredDecisionError(
                        "box needs exactly one image and joint=false"
                    )
                if len(boxes) > BOX_MAX_QUESTIONS:
                    raise StructuredDecisionError(
                        f"at most {BOX_MAX_QUESTIONS} box questions per request"
                    )
                if (
                    type(self.strategy) is not NextTokenStrategy
                    or (processor := renderer.renderer.mm_processor) is None
                    or not processor.info.allowed_mm_limits.get("image", 0)
                ):
                    return self.create_error_response(
                        "generated boxes need an autoregressive image read strategy",
                        "NotImplementedError",
                        HTTPStatus.NOT_IMPLEMENTED,
                    )
            media = self._media(request)
            lora_request = self._maybe_get_adapters(request)  # type: ignore[arg-type]
            if boxes:
                engine_client.check_admission(
                    len(boxes) + self.strategy.num_requests(questions)
                )
                joint = False
            else:
                joint = self._admit(questions, request.joint)
            trace_headers = (
                None
                if raw_request is None
                else await self._get_trace_headers(raw_request.headers)
            )
            state = self.strategy.render_state(request.state)
            if self.request_logger is not None:
                self._log_inputs(request_id, state_text(state), None, lora_request)
            read_fn = self.strategy.read_joint if joint else self.strategy.read
            data_parallel_rank = self._get_data_parallel_rank(raw_request)
            box_reads = []
            if boxes:
                box_reads = await generate_boxes(
                    cast(NextTokenStrategy, self.strategy),
                    boxes,
                    media["image"][0],
                    request.instructions,
                    state,
                    request_id=request_id,
                    chat_template_kwargs=request.chat_template_kwargs,
                    lora_request=lora_request,
                    priority=request.priority,
                    cache_salt=request.cache_salt,
                    trace_headers=trace_headers,
                    data_parallel_rank=data_parallel_rank,
                )
            reads = (
                await read_fn(
                    questions,
                    request.instructions,
                    state,
                    request_id=request_id,
                    chat_template_kwargs=request.chat_template_kwargs,
                    lora_request=lora_request,
                    priority=request.priority,
                    cache_salt=request.cache_salt,
                    trace_headers=trace_headers,
                    media=media,
                    data_parallel_rank=data_parallel_rank,
                    **read_kwargs,
                )
                if questions
                else []
            )
        except BoxOutputError as e:
            return self.create_error_response(
                e, "BadGatewayError", HTTPStatus.BAD_GATEWAY
            )
        except StructuredDecisionError as e:
            return self.create_error_response(e)
        except asyncio.CancelledError:
            return self.create_error_response("Client disconnected")

        answers: dict[str, dict[str, Any]] = {
            q.id: r.answer for q, r in zip(boxes, box_reads)
        }
        diagnostics: dict[str, QuestionDiagnostics] = {}
        canvases: list[JointCanvas] = []
        for q, read in zip(questions, reads):
            answers[q.id] = q.type.answer(q, read.probs, read.label_mass)
            diagnostics[q.id] = QuestionDiagnostics(
                label_mass=read.label_mass, argmax_is_label=read.argmax_is_label
            )
            if (slot := read.slot) is not None:
                if slot.canvas == len(canvases):
                    canvases.append(
                        JointCanvas(questions=[], width=slot.width, slots=[])
                    )
                canvases[-1].questions.append(q.id)
                canvases[-1].slots.append(slot.position)
        return StructuredDecisionResponse(
            id=request_id,
            model=self.models.model_name(lora_request),
            answers={qid: answers[qid] for qid in request.questions},
            usage=DecisionUsage(
                input_tokens=(
                    sum(r.input_tokens for r in reads)
                    + sum(r.input_tokens for r in box_reads)
                ),
                output_tokens=(
                    sum(r.output_tokens for r in reads)
                    + sum(r.output_tokens for r in box_reads)
                ),
            ),
            diagnostics=diagnostics,
            joint=JointDiagnostics(canvases=canvases) if joint else None,
        )
