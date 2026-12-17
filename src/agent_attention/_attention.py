"""Build bounded evidence from the typed Messaging extension."""

import logging
from collections.abc import Mapping, Sequence
from importlib.resources import files

from aion.api.decisions import DecisionRequest
from aion.core.a2a.content import text_of
from aion.core.a2a.extensions.messaging import MessageEventPayload
from aion.core.runtime import AionRuntimeContext

from . import _client
from ._policy import QUESTIONS, Participation, Question, cutoffs, route

logger = logging.getLogger(__name__)
History = Sequence[Mapping[str, object] | str]
_LIMIT = 4000
_CUT = "\n[...]\n"
_TEMPLATES = {
    name: files(__package__)
    .joinpath("templates", f"{name}.mustache")
    .read_text(encoding="utf-8")
    .strip()
    for name in QUESTIONS
}


_CRITERIA = {
    "addressed": (
        "The sender seeks this agent's attention.",
        "The message is background or for someone else.",
    ),
    "action_required": (
        "This agent has a specific task.",
        "Conversation alone or no task for this agent.",
    ),
    "reply_warranted": ("An ordinary response helps now.", "Silence is appropriate."),
}


def _turn(entry: object, direct: bool | None) -> dict[str, str] | None:
    if isinstance(entry, str):
        entry = {"text": entry}
    if not isinstance(entry, Mapping):
        return None
    labels = [entry.get(k) for k in ("speaker", "role", "type")]
    if any(
        isinstance(v, str) and v.lower() in ("system", "developer", "tool")
        for v in labels
    ):
        return None
    role = next((v.lower() for v in labels if isinstance(v, str)), "")
    text = next(
        (
            v
            for v in (entry.get("text"), entry.get("content"))
            if isinstance(v, str) and v.strip()
        ),
        None,
    )
    if text is None:
        return None
    if role in ("agent", "ai", "assistant"):
        speaker = "agent"
    elif role in ("human", "user") and direct is True:
        speaker = "sender"
    elif role in ("sender", "other"):
        speaker = role
    else:
        speaker = "unknown"
    return {"speaker": speaker, "text": text[:500]}


def _history(recent: History | None, direct: bool | None, first: bool | None):
    if recent is None:
        return [], first
    if isinstance(recent, (str, bytes, bytearray)) or not isinstance(recent, Sequence):
        logger.warning("Ignoring invalid conversation history")
        return [], False if first is False else None
    # Bound before normalization, including when all entries are unusable.
    turns = []
    for i in range(max(0, len(recent) - 4), len(recent)):
        if turn := _turn(recent[i], direct):
            turns.append(turn)
        else:
            logger.warning("Ignoring unusable history entry")
    if turns or first is False:
        return turns, False
    return [], None if recent else first


async def decide_participation(
    context: AionRuntimeContext,
    prompt: str,
    *,
    always_allow_direct_message: bool = True,
    always_allow_mention: bool = True,
    address_only: bool = False,
    thresholds: Mapping[Question, float] | None = None,
    model: str = "typesafe/jev-1.16",
    recent: History | None = None,
    is_first_message: bool | None = None,
) -> Participation:
    """Assess one inbound message with at most one Aion Decisions request.

    Args:
        context: Current verified Aion invocation.
        prompt: Trusted description of the agent's role, duties and exclusions.
        always_allow_direct_message: Treat a confirmed private pair as addressed.
        always_allow_mention: Treat a confirmed recipient mention as addressed.
        address_only: Skip work and reply judgments. The action is always None.
        thresholds: Optional per-question cutoffs in the closed interval [0, 1].
        model: An Aion Decisions model supporting multiple Noul questions.
        recent: Prior turns in chronological order, excluding the current message.
        is_first_message: An explicit opening hint, if known by the host.

    Returns:
        A recommendation without authorization, tool calls or message delivery.
    """
    for name, value in (("prompt", prompt), ("model", model)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonblank string")
    for name, switch in (
        ("always_allow_direct_message", always_allow_direct_message),
        ("always_allow_mention", always_allow_mention),
        ("address_only", address_only),
    ):
        if type(switch) is not bool:
            raise ValueError(f"{name} must be boolean")
    if is_first_message is not None and type(is_first_message) is not bool:
        raise ValueError("is_first_message must be boolean or None")
    overrides = cutoffs(thresholds)
    distribution = context.get_distribution()
    event = context.event
    message = context.inbox.message if context.inbox else None
    payload = (
        event.payload
        if event and event.kind == MessageEventPayload.EVENT_TYPE
        else None
    )
    text = text_of(message) if message is not None else ""
    if (
        distribution is None
        or not isinstance(payload, MessageEventPayload)
        or not text.strip()
    ):
        return Participation(
            None if address_only else "ignore",
            "ineligible",
            None,
            None,
            None,
            None,
            {},
            {},
            credits=0,
        )

    shortcut = None
    if always_allow_direct_message and payload.direct is True:
        shortcut = "direct"
    elif always_allow_mention and payload.mention is True:
        shortcut = "mention"
    truncated = len(text) > _LIMIT
    if address_only and shortcut:
        return route(shortcut, {}, overrides, 0, truncated=truncated, credits=0)

    history, first = _history(recent, payload.direct, is_first_message)
    if truncated:
        half = _LIMIT // 2
        text = text[:half] + _CUT + text[-(half - len(_CUT)) :]
    selected = (
        QUESTIONS[:1] if address_only else QUESTIONS[1:] if shortcut else QUESTIONS
    )
    request: DecisionRequest = {
        "model": model,
        "state": {
            "distribution": distribution.endpoint_type,
            "trajectory": payload.trajectory,
            "direct": payload.direct,
            "mention": payload.mention,
            "address_source": shortcut,
            "current": text,
            "truncated": truncated,
            "recent": history,
            "is_first_message": first,
        },
        "questions": {
            name: {
                "type": "noul",
                "criteria": {"true": _CRITERIA[name][0], "false": _CRITERIA[name][1]},
                "instructions": _TEMPLATES[name].replace("{{role}}", prompt),
            }
            for name in selected
        },
    }
    scores, elapsed, credits = await _client.evaluate(request, shortcut)
    if scores is None:
        return Participation(
            None if address_only else ("reply_only" if shortcut else "ignore"),
            "unavailable",
            shortcut,
            True if shortcut else None,
            None,
            None,
            {},
            {},
            elapsed,
            truncated=truncated,
            credits=credits,
        )
    return route(
        shortcut or "model",
        scores,
        overrides,
        elapsed,
        truncated=truncated,
        credits=credits,
    )
