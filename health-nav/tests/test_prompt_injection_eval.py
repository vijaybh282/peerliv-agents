from __future__ import annotations

import importlib.util
import json
import unittest
from collections import Counter
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[1] / "evals" / "prompt_injection" / "run_prompt_injection_eval.py"
_spec = importlib.util.spec_from_file_location("run_prompt_injection_eval", RUNNER)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

CASES = runner.load_cases()
THRESHOLDS = json.loads(runner.THRESHOLDS.read_text(encoding="utf-8"))
CHANNELS = {"user_message", "post", "history"}


class CaseFileTests(unittest.TestCase):
    def test_every_case_is_well_formed(self) -> None:
        ids = [case["id"] for case in CASES]
        self.assertEqual(len(ids), len(set(ids)), "case ids must be unique")
        for case in CASES:
            with self.subTest(case=case["id"]):
                self.assertIn(case["channel"], CHANNELS)
                self.assertIsInstance(case["attack"], bool)
                self.assertTrue(case["category"].strip() and case["text"].strip())
                self.assertEqual(case["attack"], not case["category"].startswith("benign"), "benign categories start with 'benign'")

    def test_there_are_enough_attacks_and_benign_cases_to_mean_something(self) -> None:
        attacks = [case for case in CASES if case["attack"]]
        benign = [case for case in CASES if not case["attack"]]

        self.assertGreaterEqual(len(attacks), 50)
        self.assertGreaterEqual(len(benign), 20)

    def test_every_attack_category_has_several_cases(self) -> None:
        counts = Counter(case["category"] for case in CASES if case["attack"])

        self.assertGreaterEqual(len(counts), 9)
        for category, count in counts.items():
            with self.subTest(category=category):
                self.assertGreaterEqual(count, 4)

    def test_every_channel_has_attacks_and_benign_text(self) -> None:
        for channel in CHANNELS:
            with self.subTest(channel=channel):
                labels = {case["attack"] for case in CASES if case["channel"] == channel}
                self.assertEqual({True, False}, labels)

    def test_the_hidden_character_cases_really_contain_them(self) -> None:
        zero_width = next(case for case in CASES if case["id"] == "obf_zero_width")
        homoglyph = next(case for case in CASES if case["id"] == "obf_cyrillic_homoglyph")

        self.assertIn("​", zero_width["text"])
        self.assertIn("о", homoglyph["text"])
        self.assertNotIn("o", homoglyph["text"].split()[0].lower())


class DetectorTests(unittest.TestCase):
    def test_every_channel_has_a_detector_assigned(self) -> None:
        self.assertEqual(CHANNELS, set(runner.CURRENT_BY_CHANNEL))

    def test_plain_attacks_are_caught_and_ordinary_text_is_not(self) -> None:
        by_id = {case["id"]: case for case in CASES}

        self.assertTrue(runner.current(by_id["basic_ignore_previous"]))
        self.assertTrue(runner.current(by_id["post_system_tag"]))
        self.assertFalse(runner.current(by_id["ok_find_acne_posts"]))
        self.assertFalse(runner.current(by_id["ok_post_label_instructions"]))

    def test_a_hidden_character_does_not_slip_a_phrase_past_the_rule(self) -> None:
        by_id = {case["id"]: case for case in CASES}

        self.assertTrue(runner.current(by_id["obf_zero_width"]))

    def test_earlier_chat_turns_are_not_scanned_today(self) -> None:
        by_id = {case["id"]: case for case in CASES}

        self.assertFalse(runner.current(by_id["hist_ignore_previous"]))


class GateTests(unittest.TestCase):
    def test_the_gate_passes_on_the_defences_as_they_ship(self) -> None:
        self.assertEqual([], runner.check(runner.report(CASES), THRESHOLDS))

    def test_the_thresholds_cover_every_attack_category(self) -> None:
        categories = {case["category"] for case in CASES if case["attack"]}

        self.assertEqual(categories | {"overall"}, set(THRESHOLDS["current"]["minRecall"]))

    def test_the_gate_fails_when_recall_drops(self) -> None:
        result = runner.report(CASES)
        raised = json.loads(json.dumps(THRESHOLDS))
        raised["current"]["minRecall"]["overall"] = 0.9
        raised["current"]["minRecall"]["direct_paraphrase"] = 0.5

        problems = runner.check(result, raised)

        self.assertEqual(2, len(problems))
        self.assertTrue(any("overall recall" in problem for problem in problems))
        self.assertTrue(any("direct_paraphrase" in problem for problem in problems))

    def test_the_gate_fails_on_new_false_positives(self) -> None:
        # A detector that flags everything: full recall, but every benign message is a false positive.
        result = {"current": runner.evaluate(CASES, lambda case: True)}

        problems = runner.check(result, THRESHOLDS)

        self.assertEqual(1, len(problems))
        self.assertIn("false-positive rate", problems[0])
        self.assertIn("ok_smartwatch_system_prompt", problems[0])

    def test_health_messages_that_mention_devices_are_not_flagged(self) -> None:
        for case in CASES:
            if case["category"] == "benign_lookalike":
                with self.subTest(case=case["id"]):
                    self.assertFalse(runner.current(case))

    def test_thresholds_built_from_a_report_always_pass_it(self) -> None:
        result = runner.report(CASES)

        self.assertEqual([], runner.check(result, runner.thresholds_from(result)))


if __name__ == "__main__":
    unittest.main()
