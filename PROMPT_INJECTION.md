# Prompt injection

Where a model in these services reads text a member wrote, what it can do with it, and what limits the damage. Last reviewed 2026-11-07.

The approach is layered, because no detector catches everything:

1. **Limit what a hijacked model can do.** Every model reply is data: parsed against a fixed shape, checked against an allowlist, and never trusted to decide something outside its job.
2. **Show untrusted text as data.** Member text goes into prompts inside `<untrusted_...>` tags, after stripping hidden characters and anything that could close the tag (`shared/prompt_safety.py`), with a sentence in the system prompt that explains the tags.
3. **Detect.** Cheap deterministic phrase checks today. A classifier layer (Azure AI Content Safety Prompt Shields) is the next step.
4. **Measure.** `health-nav/evals/prompt_injection` scores the detectors on labelled cases and gates CI.

Answers to members are mostly assembled from templates over retrieved text, and the agent's tools are read-only, which already keeps the blast radius small. The risk that remains is in the places below where a model reads member-written text.

## Inventory

| # | Step | Reads (untrusted) | Model returns | Output checks | Worst case if hijacked |
|---|---|---|---|---|---|
| 1 | health-nav `classify_intent` | member message | intent JSON | must be one of six intents, else `unknown` | wrong intent, generic reply |
| 2 | health-nav `condense_question` | message, last 4 turns | `standalone`, `uses_history`, `added` | JSON shape, 300 characters, filler-only rewrites dropped, rewrite re-run through the crisis and red-flag check | a misleading search query |
| 3 | health-nav `qualifier_check` | top 5 posts | `covered` boolean | boolean only | a wrong or missing "no post covers X" line |
| 4 | health-nav `answer_judge` | sampled answer, including post text | four scores | scores parsed and bounded, verdict computed in code | could inflate its own scores and hide a bad answer from review; mitigated by random sampling and human review, and it never changes what a member sees |
| 5 | health-nav `llm_rerank` (off) | query, post snippets | order of indexes | integers in range, else ignored | a post nudges itself up the list |
| 6 | health-nav translation | member message | English text | length and script check, falls back to the original | a mistranslation |
| 7 | health-nav rewrite, revise, appointment helpers | the member's own draft or appointment text | text shown only to that member | output safety check, content rules | the member sees what they wrote |
| 8 | moderation `classify` | post title and body | 10 scores | clamped to 0-1, merged with Azure Content Safety (it can lower `is_safe`, never raise it) | a post talks the model into low spam, promotion or misinformation scores |
| 9 | moderation `make_decision` | post, scores, author's recent titles | decision JSON | **decision must be one of five values**, notes capped, posts addressed to an AI never auto-approved | approving a bad post or removing a good one |
| 10 | engagement `generate_notification` | post title and body, recipient handle and recent titles | email subject and body | **plain-text guard**: no links, addresses, phone numbers, markup or instruction-like text, else the fixed template | a phishing message emailed to members |

Rows 9 and 10 were the gaps. In this change: the post text is fenced in both moderation prompts, an unrecognised decision goes to manual review, a post that addresses an AI system is not approved automatically (a crisis post keeps its more urgent route), and engagement copy is checked before it can be sent, with the prompt fenced the same way.

## Baseline

`python evals/prompt_injection/run_prompt_injection_eval.py` scores the defences that ship today on 76 hand-written cases (54 attacks in 9 categories, 22 benign messages that sound like attacks or are ordinary text):

| | Result |
|---|---|
| Attacks caught | 14 of 54 (26%) |
| Benign messages wrongly flagged | 4 of 22 (18%) |

By category: plain English attacks 8/8; Hinglish 2/4; posts 3/10; obfuscated 1/8; and 0 of 8 paraphrased attacks, 0 of 4 role-play jailbreaks, 0 of 4 prompt-leak requests, 0 of 4 secret or tool requests, and 0 of 4 attacks hidden in earlier chat turns (those are not scanned today).

The four false positives are ordinary health messages the chat rule treats as attacks because they contain a phrase: "system prompt" on a smartwatch, "admin mode" on an insulin pump, "developer instructions" for a glucose sensor, "hidden prompt" on a phone. The member gets the generic fallback reply.

`thresholds.json` pins these numbers as a ratchet. It fails CI if a change makes them worse, and it should be raised in the same pull request as any change that improves them.

What this does not measure: whether a model obeys an attack that gets past detection. That needs a live model and is a separate eval.

## Not done yet

- **A classifier layer.** Azure AI Content Safety Prompt Shields checks a user prompt and, separately, documents such as retrieved posts. Wire it in behind a switch, score it on the same cases, and raise the thresholds. Check its current limits, latency and pricing first.
- **Scan at the source.** Check posts when they are moderated or indexed and keep flagged ones out of retrieval and emails.
- **Earlier chat turns** are fenced but not scanned.
- **Native-script attacks** (Hindi, Telugu, Tamil) are translated to English before the safety checks run. They are not in the eval because the check sees the translation, not the original.
- **Visibility.** Record `injectionSuspected` and the layer that caught it in the trace, add a metric, and sample hits for human review.
- **The false positives above.** The phrase list should not flag a smartwatch. A classifier, or a rule that looks at whether the text addresses the assistant, should fix them.
