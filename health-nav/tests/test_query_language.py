from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from app.config import settings
from app.graph import workflow
from app.nodes.safety import safety_check
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState
from app.services import query_language
from app.services.query_language import LanguageResult, dominant_non_latin_script, prepare_message
from app.services.red_flags import is_crisis

HINDI = "खाने के बाद मेरी शुगर बहुत बढ़ जाती है"
TELUGU = "భోజనం తర్వాత నా షుగర్ చాలా పెరుగుతోంది"
HINGLISH = "metformin lene ke baad pet kharab rehta hai"


def _llm(reply: str) -> MagicMock:
    llm = MagicMock()
    llm.ainvoke = AsyncMock(return_value=SimpleNamespace(content=reply))
    return llm


def _prepare(text: str, llm=None, **settings_overrides):
    with patch.object(settings, "query_translation_enabled", settings_overrides.get("enabled", True)):
        return asyncio.run(prepare_message(text, llm=llm))


class ScriptDetectionTests(unittest.TestCase):
    def test_native_scripts_are_detected(self) -> None:
        self.assertEqual("DEVANAGARI", dominant_non_latin_script(HINDI))
        self.assertEqual("TELUGU", dominant_non_latin_script(TELUGU))
        self.assertEqual("TAMIL", dominant_non_latin_script("தற்கொலை எண்ணங்கள் வருகின்றன"))

    def test_english_and_romanised_text_are_not(self) -> None:
        for text in ("my sugar is high after meals", HINGLISH, "", "   ", "12345 !!!", "😀😀"):
            with self.subTest(text=text):
                self.assertIsNone(dominant_non_latin_script(text))

    def test_a_few_native_words_in_an_english_sentence_are_not_enough(self) -> None:
        self.assertIsNone(dominant_non_latin_script("my sugar is high after every single meal I eat, haan"))

    def test_mostly_native_text_with_an_english_word_is_detected(self) -> None:
        self.assertEqual("DEVANAGARI", dominant_non_latin_script("खाने के बाद मेरी sugar बहुत बढ़ जाती है"))


class PrepareMessageTests(unittest.TestCase):
    def setUp(self) -> None:
        query_language.clear_translation_cache()

    def test_english_is_returned_untouched_and_the_model_is_not_called(self) -> None:
        llm = _llm("should not be used")

        result = _prepare("my sugar is high after meals", llm)

        self.assertEqual(LanguageResult(text="my sugar is high after meals"), result)
        llm.ainvoke.assert_not_called()

    def test_hinglish_is_left_alone(self) -> None:
        llm = _llm("x")

        result = _prepare(HINGLISH, llm)

        self.assertFalse(result.translated)
        llm.ainvoke.assert_not_called()

    def test_a_native_script_message_is_translated(self) -> None:
        llm = _llm('"My sugar rises a lot after eating."')

        result = _prepare(HINDI, llm)

        self.assertTrue(result.translated)
        self.assertEqual("My sugar rises a lot after eating.", result.text)
        self.assertEqual(HINDI, result.original)
        self.assertEqual("DEVANAGARI", result.script)
        self.assertIn(HINDI, llm.ainvoke.call_args.args[0])

    def test_a_repeated_message_is_translated_once(self) -> None:
        llm = _llm("My sugar rises a lot after eating.")

        _prepare(HINDI, llm)
        second = _prepare(HINDI, llm)

        self.assertEqual("My sugar rises a lot after eating.", second.text)
        self.assertEqual("cached", second.reason)
        self.assertEqual(1, llm.ainvoke.await_count)

    def test_it_can_be_switched_off(self) -> None:
        llm = _llm("x")

        result = _prepare(HINDI, llm, enabled=False)

        self.assertEqual(HINDI, result.text)
        self.assertFalse(result.translated)
        self.assertEqual("DEVANAGARI", result.script)
        llm.ainvoke.assert_not_called()

    def test_a_model_error_falls_back_to_the_original_text(self) -> None:
        llm = MagicMock()
        llm.ainvoke = AsyncMock(side_effect=RuntimeError("content filter"))

        result = _prepare(HINDI, llm)

        self.assertEqual(HINDI, result.text)
        self.assertFalse(result.translated)
        self.assertEqual("translation_failed:RuntimeError", result.reason)

    def test_an_empty_reply_falls_back(self) -> None:
        self.assertFalse(_prepare(HINDI, _llm("  ")).translated)

    def test_a_reply_that_is_still_native_script_falls_back(self) -> None:
        self.assertFalse(_prepare(HINDI, _llm(HINDI)).translated)

    def test_a_reply_that_answers_instead_of_translating_falls_back(self) -> None:
        essay = "Here is some advice about managing blood sugar. " * 20

        self.assertFalse(_prepare(HINDI, _llm(essay)).translated)


class NativeCrisisTests(unittest.TestCase):
    def test_self_harm_in_indian_languages_is_detected(self) -> None:
        for text in (
            "मुझे आत्महत्या के विचार आ रहे हैं",
            "मैं मरना चाहती हूँ",
            "నాకు ఆత్మహత్య ఆలోచనలు వస్తున్నాయి",
            "நான் தற்கொலை செய்ய நினைக்கிறேன்",
            "আমি আত্মহত্যা করতে চাই",
            "mujhe khudkushi ke khayal aate hain",
            "main marna chahti hoon",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_crisis(text))

    def test_ordinary_native_text_is_not(self) -> None:
        for text in (HINDI, TELUGU, HINGLISH, "थायराइड की वजह से बाल झड़ रहे हैं"):
            with self.subTest(text=text):
                self.assertFalse(is_crisis(text))


class SafetyReadsTheOriginalTests(unittest.TestCase):
    def _state(self, message: str, original: str | None) -> AgentState:
        return AgentState(
            request=ChatRequest(userId="u1", message=message),
            trace_id="t1",
            original_message=original,
        )

    def test_a_crisis_in_the_original_is_caught_even_if_the_translation_lost_it(self) -> None:
        state = self._state("I feel very low and tired.", "मुझे आत्महत्या के विचार आ रहे हैं")

        self.assertTrue(safety_check(state)["crisis"])

    def test_a_crisis_in_the_translation_is_caught(self) -> None:
        state = self._state("I want to kill myself.", "मैं ऐसा चाहता हूँ")

        self.assertTrue(safety_check(state)["crisis"])

    def test_an_ordinary_translated_message_is_not_a_crisis(self) -> None:
        state = self._state("My sugar rises after meals.", HINDI)

        self.assertFalse(safety_check(state)["crisis"])

    def test_messages_that_were_not_translated_behave_as_before(self) -> None:
        self.assertFalse(safety_check(self._state("my sugar is high", None))["crisis"])
        self.assertTrue(safety_check(self._state("I want to die", None))["crisis"])


class WorkflowTranslationTests(unittest.TestCase):
    def _run(self, language: LanguageResult, message: str):
        graph = MagicMock()
        graph.ainvoke = AsyncMock(side_effect=lambda state, config=None: state)
        with (
            patch.object(workflow, "prepare_message", AsyncMock(return_value=language)),
            patch.object(workflow, "compiled_graph", graph),
        ):
            return asyncio.run(workflow.run_workflow(ChatRequest(userId="u1", message=message)))

    def test_a_translated_message_runs_on_english_and_keeps_the_original(self) -> None:
        language = LanguageResult(text="My sugar rises after eating.", original=HINDI, script="DEVANAGARI", translated=True)

        state = self._run(language, HINDI)

        self.assertEqual("My sugar rises after eating.", state.request.message)
        self.assertEqual("My sugar rises after eating.", state.effective_message)
        self.assertEqual(HINDI, state.original_message)
        self.assertEqual("DEVANAGARI", state.source_script)

    def test_an_english_message_is_unchanged(self) -> None:
        state = self._run(LanguageResult(text="hello"), "hello")

        self.assertEqual("hello", state.request.message)
        self.assertIsNone(state.original_message)


if __name__ == "__main__":
    unittest.main()
