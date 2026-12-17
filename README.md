# Agent Attention

Decide whether an Aion agent should speak, work, do both or stay out of a conversation.
Install from a pinned Git revision with Python 3.12 or later. The package uses the active
Aion invocation's model credentials and usage attribution.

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

The default model is `typesafe/jev-1.14`. Pass `model=` to select a compatible Aion Decisions model.
Each of `addressed`, `action_required` and `reply_warranted` uses an inclusive 0.50 cutoff.
Pass a partial `thresholds` mapping or compare `decision.with_thresholds(reply_warranted=0.35)`
locally without another request. Only scored questions have probabilities and thresholds.
`decision.margin("reply_warranted")` returns the probability minus its cutoff, or `None` if skipped.
Use the sign for the answer and the magnitude for sensitivity to threshold changes.
