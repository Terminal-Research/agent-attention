"""Exercise the library with real typed Aion contexts and deterministic scores."""

from itertools import product
from unittest.mock import AsyncMock

import pytest
from a2a.types import Message, Part, Role
from aion.core.a2a.extensions.distribution import (
    Behavior,
    Distribution,
    DistributionExtensionV1,
    Environment,
)
from aion.core.a2a.extensions.messaging import MessageEventPayload
from aion.core.a2a.models import A2AInbox
from aion.core.constants.a2a import EVENT_EXTENSION_URI_V1
from aion.core.runtime import AionRuntimeContext
from aion.core.runtime.context import Event

from agent_attention import _client, decide_participation

Q = ("addressed", "action_required", "reply_warranted")


def context(direct=None, mention=None, text="Hello", missing=None):
    msg = Message(message_id="1", role=Role.ROLE_USER, parts=[Part(text=text)])
    markup = Part(text="event envelope")
    markup.metadata.get_or_create_struct(EVENT_EXTENSION_URI_V1).update(
        {"schema": "test"}
    )
    msg.parts.append(markup)
    payload = MessageEventPayload(
        user_id="u",
        context_id="room",
        message_id="id",
        trajectory="reply" if direct is not None else "direct-message",
        direct=direct,
        mention=mention,
    )
    event = Event(
        kind="other" if missing == "kind" else payload.EVENT_TYPE,
        id="event",
        source="test",
        payload=None if missing == "payload" else payload,
        raw=None,
    )
    dist = DistributionExtensionV1(
        distribution=Distribution(
            id="dist", endpoint_type="Slack", url="https://example.org", identities=[]
        ),
        behavior=Behavior(id="behavior", behavior_key="main", version_id="1"),
        environment=Environment(
            id="env",
            name="test",
            project_id="p",
            deployment_id="d",
            configuration_variables={},
        ),
    )
    return AionRuntimeContext(
        inbox=None if missing == "inbox" else A2AInbox(message=msg, metadata={}),
        event=None if missing == "event" else event,
        distribution_extension_payload=None if missing == "distribution" else dist,
    )


@pytest.fixture
def evaluate(monkeypatch):
    mock = AsyncMock()
    monkeypatch.setattr(_client, "evaluate", mock)
    return mock


@pytest.mark.parametrize(
    "missing", ["inbox", "event", "distribution", "kind", "payload", None]
)
async def test_ineligible(missing, evaluate):
    result = await decide_participation(
        context(text="test" if missing else " ", missing=missing), "role"
    )
    assert (result.action, result.reason) == ("ignore", "ineligible")
    assert result.with_thresholds(addressed=0) is result
    evaluate.assert_not_called()


async def test_shortcuts_and_request_contract(evaluate):
    for direct, mention in product([True, False, None], repeat=2):
        for dm, tag, only in product([True, False], repeat=3):
            evaluate.reset_mock()
            source = (
                "direct" if direct and dm else "mention" if mention and tag else None
            )
            names = Q[:1] if only else Q[1:] if source else Q
            evaluate.return_value = (dict.fromkeys(names, 0.7), 2, None)
            result = await decide_participation(
                context(direct, mention),
                "role prompt",
                address_only=only,
                always_allow_direct_message=dm,
                always_allow_mention=tag,
            )
            assert result.address_source == (source or "model")
            assert result.action == (None if only else "process")
            if only and source:
                evaluate.assert_not_called()
                assert result.elapsed_ms == 0 and not result.thresholds
                continue
            evaluate.assert_awaited_once()
            request, shortcut = evaluate.await_args.args
            assert shortcut == source
            assert tuple(request["questions"]) == names
            assert request["state"]["current"] == "Hello"
            assert request["state"]["direct"] is direct
            assert request["state"]["mention"] is mention
            assert request["state"]["address_source"] == source
            for question in request["questions"].values():
                assert question["type"] == "noul"
                assert "role prompt" in question["instructions"]
                assert set(question["criteria"]) == {"true", "false"}


async def test_model_default_and_explicit_override(evaluate):
    evaluate.return_value = (dict.fromkeys(Q, 0.6), 1, None)
    await decide_participation(context(), "role")
    assert evaluate.await_args.args[0]["model"] == "typesafe/jev-1.16"
    await decide_participation(context(), "role", model="typesafe/jev-1.14")
    assert evaluate.await_args.args[0]["model"] == "typesafe/jev-1.14"


async def test_truth_table_and_replay(evaluate):
    for addressed, work, reply in product((0, 1), repeat=3):
        scores = dict(zip(Q, (addressed, work, reply), strict=True))
        evaluate.return_value = (scores, 100, None)
        result = await decide_participation(context(), "role")
        action = ("ignore", "reply_only", "process_silently", "process")[
            2 * work + reply
        ]
        assert result.action == (action if addressed else "ignore")
        expected = "model" if work or reply else "conversation_complete"
        assert result.reason == (expected if addressed else "not_addressed")
        assert result.with_thresholds() == result
    evaluate.return_value = ({"addressed": 0.2}, 6, None)
    check = await decide_participation(context(), "role", address_only=True)
    assert (
        check.action is None
        and check.addressed is False
        and check.reason == "not_addressed"
    )
    assert check.with_thresholds(addressed=0.2).reason == "model"


async def test_boundaries_and_defensive_copies(evaluate):
    scores = {"action_required": 0.5 - 1e-9, "reply_warranted": 0.42}
    evaluate.return_value = (scores, 3, None)
    initial = await decide_participation(context(True), "role")
    assert (
        initial.reason == "conversation_complete" and initial.address_source == "direct"
    )
    replay = initial.with_thresholds(reply_warranted=0.35, addressed=1)
    assert replay.action == "reply_only"
    assert replay.margin("reply_warranted") == pytest.approx(0.07)
    assert replay.margin("addressed") is None and replay.margin("action_required") < 0
    assert replay.with_thresholds(reply_warranted=0.42).margin("reply_warranted") == 0
    assert (
        replay.with_thresholds(action_required=0, reply_warranted=1).action
        == "process_silently"
    )
    assert evaluate.await_count == 1
    assert replay == await decide_participation(
        context(True), "role", thresholds={"reply_warranted": 0.35}
    )
    scores.clear()
    assert initial.probabilities["reply_warranted"] == 0.42
    with pytest.raises(TypeError):
        replay.thresholds["addressed"] = 1
    for value in (True, "0", float("inf"), float("nan"), -0.1, 1.1):
        with pytest.raises(ValueError):
            await decide_participation(
                context(), "role", thresholds={"addressed": value}
            )
        with pytest.raises(ValueError):
            initial.with_thresholds(addressed=value)
    with pytest.raises(ValueError):
        await decide_participation(context(), "role", thresholds={"other": 1})
    assert evaluate.await_count == 2


async def test_history_is_flat_bounded_and_untrusted(evaluate, caplog):
    evaluate.return_value = (dict.fromkeys(Q, 0.5), 1, None)

    async def read(recent, hint=None, direct=None):
        await decide_participation(
            context(direct, text="x" * 5000 + "cancel, no reply"),
            "role",
            recent=recent,
            is_first_message=hint,
        )
        return evaluate.await_args.args[0]["state"]

    result = await read(
        [
            "old",
            "hello",
            {"role": "user", "content": "a" * 800},
            {"type": "ai", "text": "b"},
            {"speaker": "other", "mention": True, "text": "c"},
        ],
        True,
    )
    assert result["recent"] == [
        {"speaker": "unknown", "text": "hello"},
        {"speaker": "unknown", "text": "a" * 500},
        {"speaker": "agent", "text": "b"},
        {"speaker": "other", "text": "c"},
    ]
    assert result["truncated"] and len(result["current"]) == 4000
    assert result["current"].endswith("cancel, no reply")
    assert result["is_first_message"] is False and result["mention"] is None
    assert (await read([{"role": "user", "content": "test"}], direct=True))["recent"][
        0
    ]["speaker"] == "sender"
    for invalid in (
        "private",
        b"private",
        [None, {"role": "system", "text": "private"}, {"text": {}}],
    ):
        state = await read(invalid, True)
        assert not state["recent"] and state["is_first_message"] is None
    assert "private" not in caplog.text
    assert (await read([]))["is_first_message"] is None
    assert (await read(None, True))["is_first_message"] is True


async def test_outage_never_grants_work(evaluate):
    evaluate.return_value = (None, 8000, None)
    for direct, mention, enabled in product([True, False], repeat=3):
        result = await decide_participation(
            context(direct, mention),
            "role",
            always_allow_direct_message=enabled,
            always_allow_mention=enabled,
        )
        verified = enabled and (direct or mention)
        assert result.action == ("reply_only" if verified else "ignore")
        assert result.addressed is (True if verified else None)
        assert result.action_required is result.reply_warranted is None
        assert result.reason == "unavailable" and not result.thresholds
        assert result.with_thresholds(reply_warranted=0) is result


@pytest.mark.parametrize(
    "key,value",
    [
        ("prompt", None),
        ("prompt", "  "),
        ("model", 1),
        ("model", ""),
        ("is_first_message", 1),
        ("always_allow_direct_message", "yes"),
        ("always_allow_mention", 0),
        ("address_only", None),
    ],
)
async def test_validate_before_inference(evaluate, key, value):
    with pytest.raises(ValueError, match=key):
        await decide_participation(context(), **{"prompt": "role", key: value})
    evaluate.assert_not_called()


async def test_result_usage_and_address_only_failures(evaluate):
    evaluate.return_value = (dict.fromkeys(Q, 0.5), 8, 0.25)
    long = context(text="a" * 2000 + "b" * 2001)
    result = await decide_participation(long, "role")
    current = evaluate.await_args.args[0]["state"]["current"]
    assert len(current) == 4000 and "\n[...]\n" in current
    replay = result.with_thresholds(addressed=0.6)
    assert replay.truncated and replay.credits == 0.25
    evaluate.assert_awaited_once()
    assert not (await decide_participation(context(text="x" * 4000), "role")).truncated
    evaluate.return_value = (None, 8, None)
    failed = await decide_participation(long, "role", address_only=True)
    assert failed.action is failed.addressed is failed.credits is None
    assert failed.truncated and failed.reason == "unavailable"
    for ctx in (context(missing="payload"), context(True)):
        check = await decide_participation(ctx, "role", address_only=True)
        assert check.action is None and check.credits == 0


async def test_role_substitution_never_expands_conversation_text(evaluate):
    evaluate.return_value = (dict.fromkeys(Q, 0.5), 1, None)
    await decide_participation(
        context(text="payload-only {{role}}"), "trusted {{role}}"
    )
    request = evaluate.await_args.args[0]
    for question in request["questions"].values():
        instructions = question["instructions"]
        assert instructions.count("trusted {{role}}") == 1
        assert "payload-only" not in instructions
        assert "current" in instructions and "recent" in instructions
    assert request["state"]["current"] == "payload-only {{role}}"
