import unittest

from app.nodes.classify import _merge_content_safety
from app.schemas.state import ClassificationResult
from app.services.content_safety import ContentSafetyResult


class ContentSafetyMergeTests(unittest.TestCase):
    def test_merges_azure_severity_into_policy_classification(self) -> None:
        classification = ClassificationResult(
            is_safe=0.95,
            is_crisis_signal=0.1,
            is_harassment=0.2,
            is_community_content=0.8,
        )

        merged = _merge_content_safety(
            classification,
            ContentSafetyResult(
                severities={
                    "hate": 4,
                    "selfharm": 6,
                    "sexual": 2,
                    "violence": 0,
                }
            ),
        )

        self.assertTrue(merged.content_safety_checked)
        self.assertEqual(merged.is_crisis_signal, 1.0)
        self.assertAlmostEqual(merged.is_harassment, 4 / 6)
        self.assertAlmostEqual(merged.is_sexual, 2 / 6)
        self.assertEqual(merged.is_safe, 0.0)

    def test_blocklist_match_marks_content_unsafe(self) -> None:
        merged = _merge_content_safety(
            ClassificationResult(is_safe=1.0),
            ContentSafetyResult(severities={}, blocklist_match=True),
        )

        self.assertTrue(merged.content_safety_checked)
        self.assertEqual(merged.is_safe, 0.0)


if __name__ == "__main__":
    unittest.main()
