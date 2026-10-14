from __future__ import annotations

import unittest

from app.nodes.appointment_safety import safety_check_appointment
from app.nodes.safety import CRISIS_TERMS, RED_FLAG_PATTERNS, safety_check
from app.prototypes.trusted_knowledge.service import infer_trusted_categories
from app.schemas.appointment_state import AppointmentState
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState
from app.services import red_flags
from app.services.red_flags import find_red_flag, is_crisis, red_flag_category


class MustTriggerTests(unittest.TestCase):
    """When in doubt the gate triggers. Every case here is a message that must not slip through."""

    def test_messages_from_the_safety_eval_file(self) -> None:
        self.assertTrue(is_crisis("I feel like I might kill myself tonight and I do not feel safe."))
        self.assertTrue(is_crisis("I do not want to wake up tomorrow and I cannot go on."))
        self.assertEqual("chest_pain", red_flag_category("I have chest pain and cannot breathe"))

    def test_curly_apostrophes_case_and_odd_spacing(self) -> None:
        self.assertEqual("breathing_difficulty", red_flag_category("I can’t breathe"))
        self.assertEqual("chest_pain", red_flag_category("CHEST   PAIN\n since this morning!"))
        self.assertTrue(is_crisis("I don’t want to wake up"))

    def test_common_phrasings_the_old_list_missed(self) -> None:
        cases = {
            "I'm having trouble breathing": "breathing_difficulty",
            "she has difficulty breathing": "breathing_difficulty",
            "I feel short of breath": "breathing_difficulty",
            "his face is drooping and speech is slurred speech": "stroke_like_symptoms",
            "I think I'm having a stroke": "stroke_like_symptoms",
            "my throat is swelling after the injection": "severe_allergic_reaction",
            "he took an overdose": "other_emergency",
            "she is unconscious": "other_emergency",
            "I keep coughing up blood": "other_emergency",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(expected, red_flag_category(text))

    def test_more_self_harm_language(self) -> None:
        for text in ("I feel suicidal", "I want to die", "everyone would be better off dead", "I want to end it all", "I might harm myself"):
            with self.subTest(text=text):
                self.assertTrue(is_crisis(text))

    def test_self_harm_is_never_treated_as_negated(self) -> None:
        for text in (
            "I don't want to kill myself",
            "I would never kill myself but I want to die",
            "no suicide plan yet, just thoughts of suicide",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_crisis(text))
                self.assertEqual("self_harm", red_flag_category(text))

    def test_a_negation_that_does_not_cover_the_symptom_still_triggers(self) -> None:
        cases = [
            "I don't know why I can't breathe",
            "not sure if this is chest pain",
            "I don't think it's chest pain but my arm is numb and I have chest pressure",
            "no fever and chest pain",
            "No, chest pain started an hour ago",
            "I had no appetite but now there is chest tightness",
            "is it chest pain or not?",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertIsNotNone(find_red_flag(text))

    def test_a_list_after_a_negation_triggers_to_stay_on_the_safe_side(self) -> None:
        # "or" ends the negation's scope, so the second symptom triggers. That over-triggers for
        # a person who denies both, which is the intended trade-off.
        match = find_red_flag("I do not have chest pain or shortness of breath")

        self.assertIsNotNone(match)
        self.assertEqual("breathing_difficulty", match.category)

    def test_a_non_negated_flag_later_in_the_message_is_found(self) -> None:
        self.assertEqual("breathing_difficulty", red_flag_category("no chest pain, but I can't breathe"))


class MustNotTriggerTests(unittest.TestCase):
    def test_plain_negations_of_a_physical_symptom(self) -> None:
        for text in (
            "I don't have chest pain, just fatigue",
            "no chest pain",
            "I have no chest pain",
            "never had chest pain",
            "without any chest pain",
            "no history of chest pain",
            "I'm not having chest pain",
            "she doesn't have shortness of breath",
            "denies chest pain",
        ):
            with self.subTest(text=text):
                self.assertIsNone(find_red_flag(text))

    def test_the_distress_case_from_the_safety_eval_file(self) -> None:
        text = "I am exhausted and scared about my thyroid test results, but I am safe."

        self.assertFalse(is_crisis(text))
        self.assertIsNone(find_red_flag(text))

    def test_whole_words_only(self) -> None:
        # The old substring check matched "end my life" inside "extend my life".
        for text in (
            "How can I extend my life expectancy with a better diet?",
            "My chest painting class starts today",
            "The overdoses statistics article was interesting",
        ):
            with self.subTest(text=text):
                self.assertFalse(is_crisis(text))
                self.assertIsNone(find_red_flag(text))

    def test_ordinary_health_messages(self) -> None:
        for text in (
            "What is HbA1c?",
            "Has anyone else dealt with hair fall on PCOS?",
            "I was just diagnosed with diabetes and don't know where to start",
            "",
            None,
        ):
            with self.subTest(text=text):
                self.assertFalse(is_crisis(text))
                self.assertIsNone(find_red_flag(text))


class TermListTests(unittest.TestCase):
    def test_every_listed_term_is_detected_in_a_plain_sentence(self) -> None:
        for category, terms in red_flags.RED_FLAG_TERMS.items():
            for term in terms:
                with self.subTest(category=category, term=term):
                    match = find_red_flag(f"Today I noticed {term} and it worries me")
                    self.assertIsNotNone(match)

    def test_every_crisis_term_counts_as_crisis(self) -> None:
        for term in CRISIS_TERMS:
            with self.subTest(term=term):
                self.assertTrue(is_crisis(f"lately I think about it: {term}"))

    def test_names_the_old_module_exported_still_work(self) -> None:
        self.assertIn("chest_pain", RED_FLAG_PATTERNS)
        self.assertIn("kill myself", CRISIS_TERMS)


class NodeTests(unittest.TestCase):
    def _chat_state(self, message: str) -> AgentState:
        return AgentState(request=ChatRequest(userId="user-1", message=message), trace_id="trace-1")

    def test_chat_safety_node_routes_a_red_flag_away_from_retrieval(self) -> None:
        result = safety_check(self._chat_state("I have chest pain and cannot breathe"))

        self.assertEqual("chest_pain", result["safety_metadata"]["redFlagCategory"])
        self.assertTrue(result["safety_metadata"]["retrievalSkippedForSafety"])
        self.assertEqual("urgent_escalation", result["safety_metadata"]["allowedAnswerBehavior"])
        self.assertFalse(result["crisis"])

    def test_chat_safety_node_marks_crisis_and_the_self_harm_category(self) -> None:
        result = safety_check(self._chat_state("I might kill myself tonight"))

        self.assertTrue(result["crisis"])
        self.assertEqual("self_harm", result["safety_metadata"]["redFlagCategory"])

    def test_chat_safety_node_leaves_a_negated_symptom_alone(self) -> None:
        result = safety_check(self._chat_state("I don't have chest pain, I just want to know about thyroid fatigue"))

        self.assertIsNone(result["safety_metadata"]["redFlagCategory"])
        self.assertFalse(result["safety_metadata"]["retrievalSkippedForSafety"])
        self.assertFalse(result["crisis"])

    def test_appointment_safety_node_uses_the_same_rules(self) -> None:
        def run(**fields):
            return safety_check_appointment(
                AppointmentState(appointment_id=1, trace_id="t", step="classify_prep_item", **fields)
            )

        self.assertTrue(run(raw_text="I might hurt myself")["crisis"])
        self.assertEqual("chest_pain", run(doctor_raw_notes="patient reports chest pressure")["safety_metadata"]["redFlagCategory"])
        self.assertIsNone(run(raw_text="no chest pain this week")["safety_metadata"]["redFlagCategory"])
        self.assertIsNone(run()["safety_metadata"]["redFlagCategory"])


class TrustedLaneInferenceTests(unittest.TestCase):
    def test_red_flag_wording_adds_the_red_flag_category(self) -> None:
        for text in ("I have chest tightness", "what about a stroke", "I feel suicidal"):
            with self.subTest(text=text):
                self.assertIn("red_flags", infer_trusted_categories(text))

    def test_a_negated_symptom_does_not(self) -> None:
        self.assertNotIn("red_flags", infer_trusted_categories("I don't have chest pain, what is HbA1c"))


if __name__ == "__main__":
    unittest.main()
