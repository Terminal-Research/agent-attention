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
With `address_only=True`, read `addressed`. A successful check returns `action=None` and a shortcut
needs no request. An outage preserves only an enabled shortcut. No result authorizes an operation.

Pass up to four prior turns, oldest first. A turn can be a string or a flat mapping with
`speaker` (`sender`, `agent`, `other`) and `text`. Generic user roles in shared rooms are ambiguous.
Use `is_first_message=True` only for a known opening. Empty history alone makes no such claim.
The model sees up to 500 characters per prior turn and the first and last halves of a 4,000-character
budget for the current turn. Confirm long instructions before taking action.

## Adjusting thresholds

Each of `addressed`, `action_required` and `reply_warranted` uses an inclusive 0.50 cutoff.
Pass a partial `thresholds` mapping or compare `decision.with_thresholds(reply_warranted=0.35)`
locally without another request. Only scored questions have probabilities and thresholds.
`decision.margin("reply_warranted")` returns the probability minus its cutoff, or `None` if skipped.
Use the sign for the answer and the magnitude for sensitivity to threshold changes.

## Choosing a decision model

**Jev 1.14 is the default.** In a small sales research pilot, it recognized more work
requests and had lower median latency and quoted cost than CLEF 2. To try CLEF 2,
pass its Aion model ID to the same function. Omit `model` to use the default.

```python
decision = await decide_participation(
    context, prompt, recent=history, model="cloudflare/clef-2"
)
```

### Development comparison · 2026-12-16

| Measure | `typesafe/jev-1.14` | `cloudflare/clef-2` |
| --- | ---: | ---: |
| Correct route across all four actions | **32/36 (88.9%)** | 28/36 (77.8%) |
| Correct addressing judgment when asked | 19/19 | 16/19 |
| Required work recognized | 12/15 | 8/15 |
| Warranted replies recognized | 16/16 | 11/16 |
| Unnecessary replies in the simulated host | 1 | 1 |
| Median decision time | 428 ms | 524.5 ms |
| Quoted Aion credits for 36 requests | 1.7583 | 8.6338 |

Jev correctly routed a request to pause a campaign without acknowledgment.
CLEF 2 ignored it. CLEF 2 correctly routed a readiness check to the business
workflow, while Jev selected a tool-free reply. Both models ignored a status
request that asked for silence. The expected route would let the host explain
that the result needs a reply. Neither model requested work on any of the
21 examples labeled as requiring no work.

We used the same 36 synthetic development messages, role prompt and history
for each model, alternating which model ran first. All 72 Aion Decisions requests
succeeded. On 13 direct messages and 4 mentions, verified evidence settled
addressing. The models judged work and reply on all 36 messages. Timing includes
client setup and the Decisions call. Credits are the sum of the API’s `usage.cost`
quotes. The harness simulated business effects and delivery without accessing a CRM
or sending chat messages.

All cutoffs were 0.50. Replaying the same scores with a 0.35 reply cutoff
changed no Jev routes. It changed one CLEF 2 decision from `ignore` to
`reply_only`, still missing the requested campaign change. We kept 0.50.

These are development results for [revision `37f8a32`](https://github.com/Terminal-Research/agent-attention/tree/37f8a327e04e40feeb1f9b39de138e4869440958).
Test your own role and messages before relying on these differences.

## License

[MIT](LICENSE).
