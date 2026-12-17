# Agent Attention

Decide whether an Aion agent should speak, work, do both or stay out of a conversation.
Install from a pinned Git revision with Python 3.12 or later. The package uses the active
Aion invocation's model credentials and usage attribution. See [Choosing a decision model](#choosing-a-decision-model)
for the Jev and CLEF 2 comparison.

```python
from agent_attention import decide_participation

async def assess(context, history):
    return await decide_participation(
        context,
        "You triage service incidents. Investigate outage reports and answer status questions.",
        recent=history,
    )
```

Verify the caller first. Pass a trusted description of the agent, its responsibilities and exclusions.
LangGraph nodes pass `runtime.context`. Inside an active Aion ADK callback, use
`get_aion_runtime_context()` from `aion.core.runtime`. The host controls delivery in either framework.

| Action | Host behavior |
| --- | --- |
| `ignore` | Retain the turn for context if appropriate. Skip work and reply. |
| `reply_only` | Answer conversationally without tools. On `reason == "unavailable"`, give a fixed retry notice. |
| `process_silently` | Attempt authorized work. Suppress success output. Report a blocker or missing approval once. |
| `process` | Attempt authorized work and allow a reply. |

Check authorization, current intent, confirmations and duplicate deliveries before any effect.
Apply silence before streaming begins. In LangGraph use non-streaming internal calls or
`tags=["nostream"]`, and suppress assistant state, artifacts and outbound events on success.

A typed `direct=True` or `mention=True` settles addressing. Disable either shortcut with
`always_allow_direct_message=False` or `always_allow_mention=False`. Missing flags remain unknown.
A full eligible turn makes one Decisions request, including direct messages and mentions.
With `address_only=True`, read `addressed`. The action is always `None`, even for an ineligible
turn or an outage. A shortcut needs no request. When the service is unavailable and there is
no shortcut, `addressed` is `None`. No result authorizes an operation.

If automated senders can reach your agent, enforce a durable exchange limit at the distribution.
Count concurrent replies together, retain the count across restarts and reset it on verified
human input. Stateless reply judgments alone cannot guarantee that an exchange will stop.

Pass up to four prior turns, oldest first. A turn can be a string or a flat mapping with
`speaker` (`sender`, `agent`, `other`) and `text`. Generic user roles in shared rooms are ambiguous.
Use `is_first_message=True` only for a known opening. Empty history alone makes no such claim.
The model sees up to 500 characters per prior turn. If `decision.truncated` is true, the current
input exceeded 4,000 characters. The model sees its beginning and end separated by an omission
marker when it runs. Ask for a shorter, complete instruction before acting.
`decision.credits` is the quoted Aion cost. A shortcut without inference costs zero. A missing quote
after a request yields `None`.

## Adjusting thresholds

Each of `addressed`, `action_required` and `reply_warranted` uses an inclusive 0.50 cutoff.
Pass a partial `thresholds` mapping or compare `decision.with_thresholds(reply_warranted=0.35)`
locally without another request. Only scored questions have probabilities and thresholds.
`decision.margin("reply_warranted")` returns the probability minus its cutoff, or `None` if skipped.
Use the sign for the answer and the magnitude for sensitivity to threshold changes.

## Choosing a decision model

**The default is `typesafe/jev-1.14`.** In a matched comparison Jev 1.16 missed
fewer work requests and cost half as much, but selected work more often on
messages that needed none. Choose a model based on the cost of a missed
request and the safeguards around tools. To try another model, pass its Aion ID.

```python
decision = await decide_participation(
    context, prompt, recent=history, model="typesafe/jev-1.16"
)
```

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
