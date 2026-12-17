"""Pure policy for one evaluation or a local replay."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from ._client import probability

Question = Literal["addressed", "action_required", "reply_warranted"]
Action = Literal["ignore", "reply_only", "process_silently", "process"]
AddressSource = Literal["direct", "mention", "model"]
Reason = Literal[
    "direct",
    "mention",
    "model",
    "not_addressed",
    "conversation_complete",
    "unavailable",
    "ineligible",
]
QUESTIONS: tuple[Question, ...] = ("addressed", "action_required", "reply_warranted")


def cutoffs(overrides: Mapping[Question, float] | None) -> dict[Question, float]:
    """Validate even overrides that will be skipped on this invocation."""
    if overrides is None:
        return {}
    if not isinstance(overrides, Mapping) or any(k not in QUESTIONS for k in overrides):
        raise ValueError("Expected thresholds keyed by participation question")
    return {key: probability(value) for key, value in overrides.items()}


@dataclass(frozen=True)
class Participation:
    """One recommendation, with immutable scores for model judgments only.

    Address-only evaluations never recommend an action. A host must independently authorize
    work, including when the model recommends silent processing.
    """

    action: Action | None
    reason: Reason
    address_source: AddressSource | None
    addressed: bool | None
    action_required: bool | None
    reply_warranted: bool | None
    probabilities: Mapping[Question, float]
    thresholds: Mapping[Question, float]
    elapsed_ms: int = 0
    truncated: bool = False
    credits: float | None = None

    def __post_init__(self) -> None:
        for field in ("probabilities", "thresholds"):
            object.__setattr__(
                self, field, MappingProxyType(dict(getattr(self, field)))
            )

    def margin(self, question: Question) -> float | None:
        """Return the signed distance to the applied cutoff, or None if skipped."""
        if question not in self.probabilities:
            return None
        return self.probabilities[question] - self.thresholds[question]

    def with_thresholds(
        self,
        *,
        addressed: float | None = None,
        action_required: float | None = None,
        reply_warranted: float | None = None,
    ) -> Participation:
        """Recompute the recommendation locally, retaining omitted cutoffs."""
        updates = {
            "addressed": addressed,
            "action_required": action_required,
            "reply_warranted": reply_warranted,
        }
        changes = cutoffs({k: v for k, v in updates.items() if v is not None})
        if not self.probabilities:
            return self
        return route(
            self.address_source,
            self.probabilities,
            {**self.thresholds, **changes},
            self.elapsed_ms,
            truncated=self.truncated,
            credits=self.credits,
        )


def route(
    source: AddressSource,
    scores: Mapping[Question, float],
    overrides: Mapping[Question, float],
    elapsed: int,
    *,
    truncated: bool = False,
    credits: float | None = None,
) -> Participation:
    """Apply independent thresholds without letting a reply grant authority."""
    thresholds = {key: overrides.get(key, 0.50) for key in scores}
    yes = {key: value >= thresholds[key] for key, value in scores.items()}
    addressed = source != "model" or yes["addressed"]
    work, reply = yes.get("action_required"), yes.get("reply_warranted")
    reason = source if addressed else "not_addressed"
    if work is None:
        action = None
    elif not addressed:
        action = "ignore"
    elif work:
        action = "process" if reply else "process_silently"
    elif reply:
        action = "reply_only"
    else:
        action, reason = "ignore", "conversation_complete"
    return Participation(
        action,
        reason,
        source,
        addressed,
        work,
        reply,
        scores,
        thresholds,
        elapsed,
        truncated=truncated,
        credits=credits,
    )
