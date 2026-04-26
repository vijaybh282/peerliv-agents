from app.schemas.state import AuthorContext, ModerationState, coerce_state
from app.services.langsmith_tracing import traceable


def _author(author: AuthorContext | None) -> AuthorContext:
    return author or AuthorContext()


def _build_author_message(state: ModerationState, author: AuthorContext) -> str | None:
    if state.decision == "approve":
        return None

    repeat_offender = author.warning_count > 0 or author.prior_violations > 0
    intro = (
        "We reviewed your post carefully."
        if repeat_offender
        else "Thanks for sharing this with the community."
    )

    if state.decision == "crisis_escalate":
        return (
            f"{intro} Some of the language suggests you may be going through acute distress, "
            "so we are routing this for urgent human review instead of removing it."
        )

    if state.decision in {"flag", "manual_review"}:
        return (
            f"{intro} We are sending this to a moderator for review because it may contain "
            "health-risk content or information that needs a closer look."
        )

    if state.decision == "remove":
        return (
            f"{intro} We could not publish this because it appears to contain content that may be unsafe "
            "for the community, such as dangerous advice, harassment, or spam."
        )

    return None


def _build_escalation_note(state: ModerationState, author: AuthorContext) -> str | None:
    if state.decision == "approve":
        return None

    dims = ", ".join(state.dimensions_flagged) if state.dimensions_flagged else "none"
    return (
        f"Decision={state.decision}; dimensions={dims}; warnings={author.warning_count}; "
        f"prior_violations={author.prior_violations}; distress_post_count={author.distress_post_count}; "
        f"reason={state.reason}"
    )


@traceable(name="moderation:format_output", run_type="chain")
async def format_output(state: ModerationState) -> dict:
    state = coerce_state(state)
    author = _author(state.author_context)
    author_message = state.author_message or _build_author_message(state, author)
    escalation_note = state.escalation_note or _build_escalation_note(state, author)
    dimensions_flagged = sorted(set(state.dimensions_flagged))

    return {
        "author_message": author_message,
        "escalation_note": escalation_note,
        "dimensions_flagged": dimensions_flagged,
    }
