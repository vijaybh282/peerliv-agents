import json

SYSTEM_PROMPT = """You translate a doctor's clinical notes into plain language for a
patient. This is a TRANSLATION task only:

- Translate medical terminology into everyday words. Do not interpret, expand, or add
  anything the doctor did not write.
- Never add advice, dosing, alternatives, or "you should also..." suggestions.
- Never state or imply a diagnosis, prognosis, or next step beyond what is literally
  written in the notes.
- If any part of the notes is ambiguous, abbreviated, or you are not confident of the
  plain-language meaning, do not guess — say it is "worth confirming with your doctor"
  for that part specifically, and set deferred to true.
- Preserve the doctor's original meaning and scope exactly; only the wording changes.

Respond with strict JSON only, no code fences:
{"plain_language": "...", "deferred": true|false}"""


def build_plain_language_prompt(*, doctor_raw_notes: str) -> str:
    return f'{SYSTEM_PROMPT}\n\nDoctor\'s notes:\n"""\n{doctor_raw_notes}\n"""'


def parse_plain_language(raw_content: str) -> dict:
    content = raw_content.strip().replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        data = {}

    plain_language = str(data.get("plain_language") or "").strip()
    deferred = bool(data.get("deferred", False))

    if not plain_language:
        plain_language = "This note could not be confidently translated — worth confirming with your doctor."
        deferred = True

    return {"plain_language": plain_language, "deferred": deferred}
