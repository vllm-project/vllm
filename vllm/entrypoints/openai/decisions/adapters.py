# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Translate Decisions questions and answers to and from label reads."""

import json

from .protocol import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionInputMessage,
    DecisionQuestion,
    PredicateAnswer,
    PredicateQuestion,
    ScoreAnswer,
)
from .question_types import (
    LABELS,
    Option,
    Question,
    StructuredDecisionError,
    argmax,
    build_question,
    get_question_type,
)


def make_read_question(
    index: int,
    question: DecisionQuestion,
    max_options: int = len(LABELS),
    labeled: bool = True,
) -> Question:
    if isinstance(question, PredicateQuestion):
        # The same read as a /v1/systemone noul question: yes, then no.
        return build_question(
            str(index), "noul", question.instructions, None, max_options
        )
    if isinstance(question, ChoiceQuestion):
        options = [
            Option(json.dumps(c.value, ensure_ascii=False), c.description)
            for c in question.choices
        ]
    else:
        options = [Option(level.label, level.description) for level in question.levels]
    qtype = get_question_type(question.type)
    limit = min(max_options, len(qtype.label_set)) if labeled else max_options
    if len(options) > limit:
        kind = "choices" if isinstance(question, ChoiceQuestion) else "score levels"
        raise StructuredDecisionError(
            f"This model supports at most {limit} {kind} per question"
        )
    return Question(
        id=str(index),
        type=qtype,
        instructions=question.instructions,
        options=tuple(options),
        labels=qtype.label_set[: len(options)],
    )


def make_answer(
    question: DecisionQuestion, probs: list[float], label_mass: float
) -> DecisionAnswer:
    if isinstance(question, PredicateQuestion):
        return PredicateAnswer(name=question.name, probability=probs[0])
    top = argmax(probs)
    confidence = probs[top] * label_mass
    if isinstance(question, ChoiceQuestion):
        return ChoiceAnswer(
            name=question.name,
            choice=question.choices[top].value,
            probabilities=[
                {"value": choice.value, "probability": probability}
                for choice, probability in zip(question.choices, probs)
            ],
            confidence=confidence,
        )
    return ScoreAnswer(
        name=question.name,
        score=sum(i * probability for i, probability in enumerate(probs)),
        probabilities=[
            {"value": i, "label": level.label, "probability": probability}
            for i, (level, probability) in enumerate(zip(question.levels, probs))
        ],
        confidence=confidence,
    )


def input_text(input: str | list[DecisionInputMessage]) -> str:
    if isinstance(input, str):
        return input
    return "\n\n".join(
        message.content
        if isinstance(message.content, str)
        else "\n".join(
            part.text for part in message.content if part.type == "input_text"
        )
        for message in input
    )


def input_media(input: str | list[DecisionInputMessage]) -> dict[str, list[str]]:
    media: dict[str, list[str]] = {}
    if not isinstance(input, str):
        for message in input:
            if isinstance(message.content, str):
                continue
            for part in message.content:
                if part.type == "input_image":
                    media.setdefault("image", []).append(part.image_url)
                elif part.type == "input_video":
                    media.setdefault("video", []).append(part.video_url)
    return media
