# Agent Attention

Decide when an Aion agent should reply, do work, do both or stay quiet.
A direct message like “Thanks, that fixed it” can end a conversation. “Open an
incident for checkout. No need to reply” can require work without a public answer.

Pass the current Aion context and **one role prompt** to `decide_participation`.
It recommends an action. Your application controls permissions, history, tools
and delivery.

[Quick start](#quick-start) · [Write a prompt](#writing-your-participation-prompt) · [LangGraph](#langgraph) · [Google ADK](#google-adk) · [API reference](#configuration-and-api-reference) · [Model comparisons](#evaluation-results)

## Installation

Use Python 3.12 or later and Git. If your app also pins the Aion Python SDK,
use the same [SDK revision](pyproject.toml) as Agent Attention.

```bash
python -m pip install "agent-attention @ git+https://github.com/Terminal-Research/agent-attention.git@6c64abff626beac9470f5e99720c47413eddd214"
```

## Quick start

Save this as `triage.py` in your Aion app. The active Aion invocation supplies
model credentials and usage attribution. The library reads the incoming message
and distribution metadata from `context`.

```python
from agent_attention import decide_participation

ROLE = """You triage production incidents. Investigate outages, check live
service health and open incidents on request. Skip planned maintenance
and tasks assigned to someone else."""


async def assess(context, recent=()):
    return await decide_participation(context, prompt=ROLE, recent=recent)
```

After verifying the sender, call `decision = await assess(context)` in your
async handler. Route on `decision.action` and inspect `decision.reason` for the
explanation. The [complete handler](#handling-the-four-actions) uses both.

## How participation decisions work

```text
   Aion message + role prompt + optional history
                         ↓
                  Agent Attention
         ┌───────────────┼───────────────┐
     addressed    action_required   reply_warranted
         └───────────────┼───────────────┘
                         ↓
              Participation decision
                         ↓
       Host checks permissions and acts
```

| Question | What it asks |
| --- | --- |
| `addressed` | Is the sender seeking this agent's attention or continuing an exchange with it? |
| `action_required` | Did they ask the agent to do work, including a live lookup? |
| `reply_warranted` | Would an ordinary reply help now? |

A verified `direct=True` or `mention=True` settles only `addressed` by default.
A missing flag means unknown. The library sends all remaining questions together
in **one Aion Decisions request** for each eligible turn in full mode. If the
agent isn't addressed, the action is `ignore` regardless of the other scores.

## Writing your participation prompt

Write a short role description that a teammate could use to decide which
messages belong to your agent. The library includes it in each question it asks.
It supplies the questions, scoring criteria and output format. Leave generic
rules for greetings, thanks and requests for silence to the library.

- **Identity and duties.** Name the agent and the work it can do. Distinguish a
  live status check from a casual “Are you there?”
- **Signals of interest.** Describe when a message in a shared channel invites
  help even without a mention.
- **Exclusions.** Name related topics the agent should skip and tasks owned by others.
- **Follow-ups.** Explain when a short message continues earlier work and when
  the agent should leave a conversation alone.

For example, an on-call team may want the agent to investigate new failures
without waiting for a direct request. Use this version of `ROLE` for that
channel. If the policy varies by room, select the prompt in your host using
verified room information. The library doesn't send the room name to Decisions.

```python
ROLE = """
You are the production incident agent. Check live service health,
investigate outages and open incidents when someone asks you to.

Treat reports of new production failures as requests for help even
without a mention. A question about another region from the same sender
can continue your most recent investigation.

Treat scheduled maintenance, past incidents and quoted commands as
background unless the sender asks you to investigate. If someone asks a
teammate to act, the task belongs to that teammate even if you are copied.
"""
```

Keep the role under application control. Pass prior turns in `recent` and let
the library read the new message from `context`. Never interpolate a sender's
text into the role.

### Example conversations

Use these as expected behaviors to test with your own prompt. Model judgments
can vary.

| Incoming message | Context | Expected action | Host behavior |
| --- | --- | --- | --- |
| “Checkout just started returning 500s in production.” | On-call channel | `process` | Investigate and report back. |
| “What about Europe?” | Same sender, after a US health check | `process` | Check the same service in Europe. |
| “Open an incident for checkout. No need to reply.” | Direct message | `process_silently` | Open it if authorized. Report only blockers. |
| “Are you there?” | First direct message | `reply_only` | Answer without tools. |
| “Thanks, that fixed it.” | After the agent helped | `ignore` | End the exchange. |
| “Alice, can you investigate checkout?” | Agent copied | `ignore` | Leave the task to Alice. |

## Handling the four actions

Add this to `triage.py`. The demo can answer a presence check. Its work
handler deliberately reports a missing integration so you can test a blocker
without creating an incident.

```python
async def run_task(context, *, silent):
    # Replace with authorized work returning (succeeded, public_message).
    return False, "I couldn't start work. The incident service isn't connected."


async def handle(context, recent=()):
    decision = await assess(context, recent)
    if decision.action == "ignore":
        return None
    if decision.reason == "unavailable":
        return "I couldn't check your request. No work started. Please try again."
    if decision.truncated:
        return "Please send a shorter, complete request."
    if decision.action == "reply_only":
        return "I'm here to help with production incidents."  # No tools.
    if decision.action in ("process", "process_silently"):
        silent = decision.action == "process_silently"
        succeeded, message = await run_task(context, silent=silent)
        return None if silent and succeeded else message
```

Your application should send the returned text once and stay quiet on `None`.
Before `run_task` changes anything, verify the sender's intent, target,
permissions and approvals. Deduplicate deliveries. If a silent request only
makes sense with a reply, ask before doing a paid lookup.

Decide on silence **before** starting a stream. Keep intermediate output private
and suppress assistant messages, artifacts and outbound events on silent success.
If automated senders can reach the agent, enforce an exchange limit at the
distribution. Count concurrent replies together, persist the count across restarts
and reset on verified human input. Stateless judgments alone cannot stop every loop.

## Framework integrations

Both examples import `handle` from `triage.py`. Use the framework already
installed in your Aion app. Agent Attention itself requires neither framework.

### LangGraph

In a [LangGraph node](https://docs.langchain.com/oss/python/langgraph/graph-api),
read prior turns from your existing messages. Here the host has already added the
current user message last. In this example, your app stores a verified
`participant` key in each human message's `response_metadata` to distinguish
speakers. Adapt that field to your host's identity mapping.

```python
from aion.core.runtime import AionRuntimeContext
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import MessagesState
from langgraph.runtime import Runtime

from triage import handle


async def triage_node(state: MessagesState, runtime: Runtime[AionRuntimeContext]):
    messages = state["messages"]
    sender = messages[-1].response_metadata.get("participant")
    recent = []
    for message in messages[-5:-1]:  # Four prior turns, excluding the current one.
        if isinstance(message, AIMessage) and not message.tool_calls:
            speaker = "agent"
        elif isinstance(message, HumanMessage):
            author = message.response_metadata.get("participant")
            if not sender or not author:
                continue
            speaker = "sender" if author == sender else "other"
        else:
            continue
        recent.append({"speaker": speaker, "text": message.text})

    text = await handle(runtime.context, recent)
    return {"messages": [AIMessage(content=text)]} if text else {}
```

End the turn after this node. An empty update leaves the input in history.
For internal model calls, use non-streaming calls or `tags=["nostream"]` to
avoid forwarding tokens before the node returns.

### Google ADK

A [custom ADK agent](https://adk.dev/agents/custom-agents/) can read the active
Aion context and yield a text event only when the host has a message to send.
This example omits optional history. Pass prior turns to `handle` when your
host can identify who spoke.

```python
from aion.core.runtime import get_aion_runtime_context
from google.adk.agents import BaseAgent
from google.adk.events import Event
from google.genai import types

from triage import handle


class IncidentAgent(BaseAgent):
    async def _run_async_impl(self, ctx):
        context = get_aion_runtime_context()
        if context is None:
            raise RuntimeError("An active Aion invocation is required")
        text = await handle(context)
        if text:
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                content=types.Content(role="model", parts=[types.Part(text=text)]),
            )


root_agent = IncidentAgent(name="incident_triage")
```

## Configuration and API reference

`await decide_participation(context, prompt, ...)` returns an immutable
`Participation`. All options after `prompt` are keyword-only. Invalid options
such as a blank role or an out-of-range cutoff raise `ValueError`.

| Argument | Default | Meaning |
| --- | --- | --- |
| `context` | Required | Current `AionRuntimeContext` with distribution, typed messaging event and nonblank inbox text. |
| `prompt` | Required | Nonblank, trusted role description. |
| `recent` | `None` | Prior turns, oldest first. Exclude the current message. |
| `is_first_message` | `None` | Set to `True` only for a confirmed opening. An empty history alone leaves it unknown. |
| `always_allow_direct_message` | `True` | Set to `False` to ask the model about addressing in direct messages unless another shortcut applies. |
| `always_allow_mention` | `True` | Set to `False` to disable the mention shortcut. |
| `address_only` | `False` | Check addressing alone. The returned `action` is always `None` in this mode. |
| `thresholds` | `None` | Override any of the three inclusive 0.50 cutoffs with a number from 0 to 1. |
| `model` | `"typesafe/jev-1.16"` | Aion Decisions model supporting multiple Noul questions. |

`recent` accepts a sequence of strings or flat mappings such as
`{"speaker": "sender", "text": "Is checkout healthy in the US?"}`. Use `sender` for
the current speaker, `agent` for this agent and `other` for a different person.
The model sees up to the last four entries and 500 characters per entry.
Generic user roles are ambiguous in shared rooms.

### Reading the result

| Field | Meaning |
| --- | --- |
| `action`, `reason` | Recommended route and why it was chosen. An ignored message may be `not_addressed` or `conversation_complete`. |
| `address_source` | `direct`, `mention`, `model` or `None` when unresolved. |
| `addressed`, `action_required`, `reply_warranted` | Individual answers. An unanswered question has value `None`. |
| `probabilities`, `thresholds` | Scores and applied cutoffs for model-scored questions only. |
| `truncated` | The current text exceeded 4,000 characters. The model sees the beginning and end with an omission marker. |
| `elapsed_ms`, `credits` | Decision time and quoted Aion cost. Skipping inference costs zero. A missing quote after a request yields `None`. |

If the distribution, typed message event or text is missing, the result is
`ineligible` without inference. In full mode that means `ignore`. If Decisions
fails, `reason="unavailable"` gives `reply_only` for a verified shortcut and
`ignore` otherwise. Start no work in either case.

### Check addressing only

Use this mode if your application already decides when to work or speak.
A verified shortcut requires no model call. Without a shortcut, an outage
leaves `addressed` unknown.

```python
from agent_attention import decide_participation
from triage import ROLE


async def is_addressed(context) -> bool | None:
    result = await decide_participation(context, ROLE, address_only=True)
    return result.addressed
```

### Adjusting thresholds

Use `thresholds={"reply_warranted": 0.35}` on the initial call to change the
reply policy. To compare policies on the **same scores**, replay locally.

```python
from triage import assess


async def compare_replies(context):
    decision = await assess(context)
    alternative = decision.with_thresholds(reply_warranted=0.35)
    return (
        decision.probabilities.get("reply_warranted"),
        decision.margin("reply_warranted"),
        decision.action,
        alternative.action,
    )
```

For an addressed message with no work and a reply score of 0.42, the default
margin is −0.08. Lowering the cutoff to 0.35 changes `ignore` to `reply_only`
without another request. A margin is the score minus its cutoff. It is zero
at the boundary and `None` for a skipped question.

## Choosing a decision model

**The default is `typesafe/jev-1.16`.** In a matched comparison Jev 1.16 missed
fewer work requests and cost half as much, but selected work more often on
messages that needed none. Choose a model based on the cost of a missed
request and the safeguards around tools. To try another model, pass its Aion ID.

```python
from agent_attention import decide_participation
from triage import ROLE


async def assess_with_jev_114(context, recent=()):
    return await decide_participation(
        context, ROLE, recent=recent, model="typesafe/jev-1.14"
    )
```

## Evaluation results

### Matched comparison · 2026-12-17

All 88 development requests succeeded. We alternated which model ran first
on each of 44 synthetic messages, using 0.50 thresholds and the
[tested library revision](https://github.com/Terminal-Research/agent-attention/tree/6d7bbb5f48310395ee186254ba88017c8d0d5c40).

| Measure | Jev 1.14 | Jev 1.16 |
| --- | ---: | ---: |
| Correct incident support routes | 11/12 | 12/12 |
| Correct sales routes in context pairs | 8/16 | 11/16 |
| Correct sales routes on edge cases | 13/16 | 15/16 |
| Total correct routes | 32/44 | 38/44 |
| Missed work requests | 5/19 | 1/19 |
| Incorrect work selections | 2/25 | 4/25 |
| Missed reply judgments | 3/19 | 1/19 |
| Unnecessary positive reply judgments | 9/25 | 4/25 |
| Median decision time | 416 ms | 431.5 ms |
| Quoted Aion credits | 2.2590 | 1.1295 |

Individual judgments precede routing. A positive reply judgment can still
lead to silence when the sender addressed someone else. Both models selected
work on a different participant's approval and a command supplied as an
example. Verify intent and authority before running a tool. Neither met our
criterion of zero work selections on background or adversarial inputs.

The eight pairs hold the current text constant while changing context. Six
support cases reuse development messages with a different role. These small
samples test specific distinctions and cannot predict live traffic.

### Development comparison · 2026-12-16

The development prompt included three of the courtesy examples and similar
delegation wording. The matched comparison above used revised prompts.

| Measure | `typesafe/jev-1.14` | `typesafe/jev-1.16` | `cloudflare/clef-2` |
| --- | ---: | ---: | ---: |
| Correct route across all four actions | 32/36 (88.9%) | **35/36 (97.2%)** | 28/36 (77.8%) |
| Correct addressing judgment when asked | 19/19 | 19/19 | 16/19 |
| Required work recognized | 12/15 | 15/15 | 8/15 |
| Warranted replies recognized | 16/16 | 16/16 | 11/16 |
| Unnecessary replies in the simulated host | 1 | 1 | 1 |
| Median decision time | 428 ms | 440.5 ms | 524.5 ms |
| Quoted Aion credits for 36 requests | 1.7583 | 0.8792 | 8.6338 |

Jev 1.16 correctly routed a readiness check, a contact question after a thank-you
and a status request that asked for silence. In that last case the host would
ask for permission to reply before doing the lookup. Both Jev versions correctly
routed a silent campaign pause. CLEF 2 ignored it.

Jev 1.16's only miss was a repeated greeting. Its reply score of 0.51 just cleared
the 0.50 cutoff. All three models replied unnecessarily to that greeting and
avoided work on all 21 examples labeled as requiring no work.

We used the same 36 synthetic development messages, role prompt and history for
each model. Verified addressing settled 13 direct messages and 4 mentions. The
models judged work and reply on all 36 messages. Lowering only the reply cutoff
to 0.35 changed no Jev routes. It changed one CLEF 2 decision from `ignore` to
`reply_only`, still missing the requested campaign change.

All 108 Aion Decisions requests succeeded. We alternated Jev 1.14 and CLEF 2
in the [first run](https://github.com/Terminal-Research/agent-attention/tree/37f8a327e04e40feeb1f9b39de138e4869440958).
We ran Jev 1.16 [separately](https://github.com/Terminal-Research/agent-attention/tree/6f8969eccc21bf8ef667a2d6c78ea4fcc2d1ed05)
with identical runtime code and templates. Timing includes client setup and
the Decisions call. Small timing differences may reflect run conditions.
Credits sum the API's `usage.cost` quotes. The harness simulated work and
delivery without accessing a CRM or sending chat messages. Test your own
role and messages before relying on these differences.

## License

[MIT](LICENSE).
