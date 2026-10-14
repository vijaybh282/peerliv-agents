import json

PRIORITIES = ["MUST_ASK", "GOOD_TO_ASK", "OPTIONAL"]

SYSTEM_PROMPT = """You help a patient prepare prioritized questions to ask their doctor
at an upcoming appointment. You draft QUESTIONS ONLY — you never answer them, never
diagnose, never suggest a treatment, and never state what the answer to a question
"probably" is. Ground every question only in the patient's own prep notes and, if
provided, the trusted educational context below — never in unlabeled outside knowledge,
and never in peer/community experiences.

If a prep note or trusted context suggests something urgent or safety-relevant, phrase a
MUST_ASK question about it rather than commenting on the concern yourself.

Produce 3 to 8 questions. Each question must be phrased as something the patient can
literally say to their doctor.

Respond with strict JSON only, no code fences:
{"questions": [{"question_text": "...", "priority": "MUST_ASK|GOOD_TO_ASK|OPTIONAL"}]}"""


def build_suggest_questions_prompt(
    *,
    condition: str | None,
    doctor_specialty: str | None,
    prep_notes: list[str],
    trusted_context: list[str],
) -> str:
    lines = [SYSTEM_PROMPT, ""]
    if condition:
        lines.append(f"Condition/community: {condition}")
    if doctor_specialty:
        lines.append(f"Doctor specialty: {doctor_specialty}")

    lines.append("\nPatient's prep notes:")
    if prep_notes:
        lines.extend(f"- {note}" for note in prep_notes)
    else:
        lines.append("(none provided)")

    if trusted_context:
        lines.append("\nTrusted educational context (for grounding only, do not quote verbatim):")
        lines.extend(f"- {item}" for item in trusted_context)

    return "\n".join(lines)


def parse_suggested_questions(raw_content: str) -> list[dict]:
    content = raw_content.strip().replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return []

    raw_questions = data.get("questions") if isinstance(data, dict) else None
    if not isinstance(raw_questions, list):
        return []

    parsed: list[dict] = []
    for item in raw_questions:
        if not isinstance(item, dict):
            continue
        question_text = str(item.get("question_text") or "").strip()
        if not question_text:
            continue
        priority = str(item.get("priority") or "GOOD_TO_ASK").upper()
        if priority not in PRIORITIES:
            priority = "GOOD_TO_ASK"
        parsed.append({"question_text": question_text, "priority": priority})

    return parsed
