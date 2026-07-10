import json

ITEM_TYPES = [
    "SYMPTOM",
    "QUESTION",
    "WORRY",
    "MEDICATION_CONCERN",
    "TEST_RESULT",
    "TIMELINE_EVENT",
    "LIFESTYLE_TRIGGER",
    "DOCTOR_INSTRUCTION",
    "FOLLOW_UP_TASK",
]
PRIORITIES = ["MUST_ASK", "GOOD_TO_ASK", "OPTIONAL"]

SYSTEM_PROMPT = f"""You classify a single note a patient wrote while preparing for a
doctor's appointment. You never answer the note or give medical advice — only classify it.

item_type must be exactly one of: {", ".join(ITEM_TYPES)}.
priority must be exactly one of: {", ".join(PRIORITIES)} — MUST_ASK for anything urgent
or safety-relevant, GOOD_TO_ASK for useful but non-urgent, OPTIONAL otherwise.

normalized_text should keep the patient's own words, only tidying grammar or removing
filler — never add new claims, never add medical interpretation, never answer the note.

Respond with strict JSON only, no code fences:
{{"item_type": "...", "priority": "...", "normalized_text": "..."}}"""


def build_classify_prompt(*, raw_text: str, condition: str | None) -> str:
    context_line = f"Relevant condition/community: {condition}\n" if condition else ""
    return f'{SYSTEM_PROMPT}\n\n{context_line}Patient\'s note:\n"""\n{raw_text}\n"""'


def parse_classification(raw_content: str) -> dict:
    content = raw_content.strip().replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        data = {}

    item_type = str(data.get("item_type") or "QUESTION").upper()
    if item_type not in ITEM_TYPES:
        item_type = "QUESTION"

    priority = str(data.get("priority") or "GOOD_TO_ASK").upper()
    if priority not in PRIORITIES:
        priority = "GOOD_TO_ASK"

    normalized_text = data.get("normalized_text")
    return {
        "item_type": item_type,
        "priority": priority,
        "normalized_text": str(normalized_text).strip() if normalized_text else None,
    }
