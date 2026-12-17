"""One isolated, bounded Aion Decisions request per evaluation."""

import asyncio
import logging
from math import isfinite
from time import perf_counter

from aion.api import aion_openai_config
from aion.api.decisions import DecisionRequest, create_decision_async
from openai import AsyncOpenAI

_TIMEOUT_SECONDS = 8
logger = logging.getLogger(__name__)


def probability(value: object) -> float:
    """Validate an affirmative probability or threshold without coercion."""
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("Expected a number between zero and one")
    return float(value)


def _validate(answers: dict, questions: dict) -> dict[str, float]:
    if not isinstance(answers, dict) or answers.keys() != questions.keys():
        raise ValueError("Unexpected Decisions answer set")
    scores = {}
    for name, answer in answers.items():
        if answer["type"] != "noul":
            raise ValueError("Unexpected Decisions answer type")
        scores[name] = probability(answer["noul"])
    return scores


async def evaluate(
    request: DecisionRequest, shortcut: str | None
) -> tuple[dict[str, float] | None, int]:
    """Return all scores and elapsed milliseconds, or no scores on failure."""
    start = perf_counter()
    try:
        async with asyncio.timeout(_TIMEOUT_SECONDS):
            config = aion_openai_config()
            kwargs = config.async_openai_kwargs()
            try:
                client = AsyncOpenAI(**kwargs, max_retries=0)
            except Exception:
                await kwargs["http_client"].aclose()
                raise
            async with client:
                result = await create_decision_async(client, request)
                scores = _validate(result["answers"], request["questions"])
            usage = result.get("usage")
            cost = usage.get("cost") if isinstance(usage, dict) else None
            if (
                type(cost) in (int, float)
                and 0 <= cost
                and (type(cost) is int or isfinite(cost))
            ):
                logger.info("Attention usage", extra={"attention_credits": cost})
    except Exception as error:  # noqa: BLE001 - isolate SDK and transport failures
        # CancelledError propagates. Never log provider exceptions or content.
        elapsed = round((perf_counter() - start) * 1000)
        status = getattr(error, "status_code", None)
        logger.warning(
            "Attention unavailable cause=%s status=%s shortcut=%s elapsed_ms=%d",
            type(error).__name__,
            status if type(status) is int else "unknown",
            shortcut,
            elapsed,
        )
        return None, elapsed
    return scores, round((perf_counter() - start) * 1000)
