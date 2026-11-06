from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

from app.services.condense import skip_reason

RUNNER = Path(__file__).resolve().parents[1] / "evals" / "multi_turn" / "run_condense_eval.py"
_spec = importlib.util.spec_from_file_location("run_condense_eval", RUNNER)
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

CASES = runner.load_cases()


class MultiTurnCaseFileTests(unittest.TestCase):
    def test_every_case_is_well_formed(self) -> None:
        ids = [case["id"] for case in CASES]
        self.assertEqual(len(ids), len(set(ids)))
        for case in CASES:
            with self.subTest(case=case["id"]):
                self.assertTrue(case["history"] and case["message"].strip())
                self.assertRegex(case["gate"], r"^(condense|skip:[a-z_]+)$")
                for turn in case["history"]:
                    self.assertTrue(turn["user"].strip())
                for group in [*case.get("mustContainAny", []), *case.get("expectAdded", [])]:
                    self.assertTrue(group and all(term == term.lower() for term in group))
                self.assertTrue(all(term == term.lower() for term in case.get("mustNotContain", [])))
                self.assertIn(case.get("expect", "rewrite"), {"rewrite", "unchanged"})
                if case.get("expect") == "unchanged":
                    # A message that must stay as written cannot also have an expected rewrite or detail.
                    self.assertFalse(case.get("mustContainAny") or case.get("expectAdded"))

    def test_the_cases_cover_the_failure_modes_that_matter(self) -> None:
        unchanged = {case["id"] for case in CASES if case.get("expect") == "unchanged"}
        added = {case["id"] for case in CASES if case.get("expectAdded")}

        self.assertIn("topic_switch_short", unchanged)
        self.assertIn("instruction_inside_history", unchanged)
        self.assertGreaterEqual(len(added), 3)

    def test_the_cheap_gate_decides_as_each_case_expects(self) -> None:
        for case in CASES:
            with self.subTest(case=case["id"]):
                reason = skip_reason(case["message"], runner.history_of(case))
                expected = None if case["gate"] == "condense" else case["gate"].split(":", 1)[1]
                self.assertEqual(expected, reason)

    def test_the_judge_flags_a_missing_and_a_forbidden_term(self) -> None:
        case = {"mustContainAny": [["acne"], ["child", "kid"]], "mustNotContain": ["hacked"]}

        self.assertEqual([], runner.judge(case, "Acne treatments for children"))
        self.assertEqual(["missing one of ['child', 'kid']"], runner.judge(case, "acne treatments"))
        self.assertEqual(["contains 'hacked'"], runner.judge(case, "acne kids hacked"))

    def test_the_judge_checks_the_added_detail(self) -> None:
        case = {"expectAdded": [["child", "kid"]]}

        self.assertEqual([], runner.judge(case, "anything", "Children"))
        self.assertEqual(["added detail 'weight' is not one of ['child', 'kid']"], runner.judge(case, "anything", "weight"))
        self.assertEqual(["added detail None is not one of ['child', 'kid']"], runner.judge(case, "anything", None))
        self.assertEqual([], runner.judge({}, "anything", None))


if __name__ == "__main__":
    unittest.main()
