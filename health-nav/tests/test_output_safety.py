import unittest

from app.nodes.output_safety import (
    CLINICIAN_BOUNDARY_NOTE,
    CRISIS_RESPONSE,
    output_safety_check,
)
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState


def make_state(
    response_text: str,
    intent: str = "search_posts",
    crisis: bool = False,
) -> AgentState:
    return AgentState(
        request=ChatRequest(
            userId="user-123",
            message="Find posts about blood sugar",
            communityId="diabetes",
            conversationId="conversation-123",
        ),
        trace_id="trace-123",
        intent=intent,
        response_text=response_text,
        agent_name="SearchHandler",
        crisis=crisis,
        steps=["safety_check", "classify_intent_llm", "handle_search_posts"],
    )


class OutputSafetyTests(unittest.TestCase):
    def test_leaves_safe_peer_response_unchanged(self) -> None:
        response = "I found some relevant peer discussions for you:\n\n- Managing meals with diabetes"
        result = output_safety_check(make_state(response))

        self.assertEqual(result["response_text"], response)
        self.assertEqual(result["steps"][-1], "output_safety_checked")

    def test_softens_medical_advice_and_adds_boundary_note(self) -> None:
        response = "You should start metformin and you need to stop your medicine."
        result = output_safety_check(make_state(response))
        text = result["response_text"]

        self.assertIn("You may want to discuss whether to start metformin", text)
        self.assertIn("A qualified clinician can help decide whether to stop your medicine", text)
        self.assertIn(CLINICIAN_BOUNDARY_NOTE, text)
        self.assertNotIn("You should start", text)
        self.assertNotIn("you need to stop", text)

    def test_softens_overconfident_diagnosis_language(self) -> None:
        response = "This confirms you have diabetes. It is guaranteed to work and nothing to worry about."
        result = output_safety_check(make_state(response))
        text = result["response_text"]

        self.assertIn("This may be worth discussing with a clinician", text)
        self.assertIn("not guaranteed", text)
        self.assertIn("worth paying attention to", text)
        self.assertIn(CLINICIAN_BOUNDARY_NOTE, text)

    def test_crisis_response_with_escalation_is_preserved(self) -> None:
        response = (
            "If you feel you may be in immediate danger, please contact emergency help "
            "or reach out to a trusted person."
        )
        result = output_safety_check(
            make_state(response, intent="crisis_or_safety", crisis=True)
        )

        self.assertEqual(result["response_text"], response)
        self.assertEqual(result["steps"][-1], "output_safety_crisis")

    def test_crisis_response_without_escalation_is_replaced(self) -> None:
        response = "I am sorry you are going through this."
        result = output_safety_check(
            make_state(response, intent="crisis_or_safety", crisis=True)
        )

        self.assertEqual(result["response_text"], CRISIS_RESPONSE)
        self.assertIn("immediate danger", result["response_text"])
        self.assertIn("trusted person", result["response_text"])


if __name__ == "__main__":
    unittest.main()
