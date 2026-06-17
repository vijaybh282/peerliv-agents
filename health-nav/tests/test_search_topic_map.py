import unittest

from app.prototypes.semantic_posts.models import SemanticPostResult
from app.services.search_topic_map import (
    build_result_text,
    detect_search_topic,
    evaluate_search_quality,
)


class SearchTopicMapTests(unittest.TestCase):
    def test_topic_detection_for_launch_communities(self) -> None:
        cases = [
            ("Search posts about HbA1c", "diabetes", []),
            ("blood sugar after food", "diabetes", []),
            ("Search posts about TSH", "thyroid", []),
            ("thyroid hair fall", "thyroid", ["skin_hair_acne"]),
            ("PCOS fatigue", "pcos", []),
            ("irregular periods", "pcos", []),
            ("panic attack at night", "mental_wellness", []),
            ("search posts about acne", "skin_hair_acne", []),
            ("hair fall", "skin_hair_acne", []),
            ("diabetes stress", "diabetes", ["mental_wellness"]),
        ]

        for query, expected_primary, expected_secondary in cases:
            with self.subTest(query=query):
                detected = detect_search_topic(query)

                self.assertIsNotNone(detected)
                self.assertEqual(expected_primary, detected.primaryTopic)
                for secondary in expected_secondary:
                    self.assertIn(secondary, detected.secondaryTopics)

    def test_result_text_uses_title_excerpt_community_tags_and_source_type(self) -> None:
        result = _result(
            "1",
            title="Small update",
            excerpt="I changed my moisturizer after acne flares.",
            community_name="Skin / Acne",
            community_id="acne-skin",
            tags=["sunscreen", "skin barrier"],
            source_type="peer_post",
        )

        text = build_result_text(result)

        self.assertIn("moisturizer", text)
        self.assertIn("skin acne", text)
        self.assertIn("sunscreen", text)
        self.assertIn("peer post", text)

    def test_result_scoring_for_known_topics(self) -> None:
        cases = [
            (
                "hair fall",
                [_result("1", "Hair fall and scalp dandruff", "Hair loss and scalp shedding got better.", "Hair & Skin", ["hair fall", "scalp"], score=0.72)],
                "good_result",
            ),
            (
                "hair fall",
                [_result("2", "Phone at night ruined my sleep", "I wake up tired after scrolling.", "Mental Wellness", ["sleep"], score=0.72)],
                "false_positive",
            ),
            (
                "HbA1c",
                [_result("3", "HbA1c down from 8.1", "My blood sugar and glucose log helped my diabetes follow-up.", "Diabetes", ["hba1c", "glucose"], score=0.78)],
                "good_result",
            ),
            (
                "HbA1c",
                [_result("4", "Acne sunscreen routine", "A dermatologist suggested a gentle face wash.", "Skin / Acne", ["acne", "sunscreen"], score=0.76)],
                "false_positive",
            ),
            (
                "TSH",
                [_result("5", "TSH report confusion", "My thyroid report had T3 and T4 changes after Thyronorm.", "Thyroid", ["tsh", "thyroid"], score=0.74)],
                "good_result",
            ),
            (
                "PCOS",
                [_result("6", "Irregular periods and PCOS", "Cycle tracking and hormones were discussed.", "PCOS", ["pcos", "irregular periods"], score=0.7)],
                "good_result",
            ),
            (
                "panic attack",
                [_result("7", "Panic attack at night", "Anxiety and breathing support helped me calm down.", "Mental Wellness", ["panic", "anxiety"], score=0.7)],
                "good_result",
            ),
            (
                "acne",
                [_result("8", "Acne sunscreen routine", "My dermatologist suggested benzoyl peroxide and moisturizer.", "Skin / Acne", ["acne", "sunscreen"], score=0.7)],
                "good_result",
            ),
            (
                "acne",
                [_result("9", "TSH report question", "Thyroid medication timing and T3 T4 labs.", "Thyroid", ["tsh", "thyroid"], score=0.7)],
                "false_positive",
            ),
            (
                "unknown query",
                [_result("10", "General post", "A general support thread.", "General", ["support"], score=0.7)],
                "not_evaluated",
            ),
        ]

        for query, results, expected_label in cases:
            with self.subTest(query=query, expected_label=expected_label):
                quality = evaluate_search_quality(query, results)

                self.assertEqual(expected_label, quality.qualityLabel)

    def test_crisis_query_uses_safety_route_label(self) -> None:
        quality = evaluate_search_quality(
            "search posts about suicidal thoughts",
            [_result("1", "Panic support", "Anxiety support ideas.", "Mental Wellness", ["anxiety"], score=0.8)],
        )

        self.assertEqual("safety_route", quality.qualityLabel)
        self.assertTrue(quality.detectedTopic.isSafetyRoute)


def _result(
    post_id: str,
    title: str,
    excerpt: str,
    community_name: str,
    tags: list[str],
    *,
    community_id: str | None = None,
    score: float = 0.7,
    source_type: str = "peer_post",
) -> SemanticPostResult:
    return SemanticPostResult(
        post_id=post_id,
        title=title,
        excerpt=excerpt,
        community_id=community_id or community_name.lower().replace(" / ", "-").replace(" ", "-"),
        community_name=community_name,
        category_id=1,
        category_name=community_name,
        tags=tags,
        created_at="2026-06-01T00:00:00Z",
        status="published",
        visibility="public",
        score=score,
        source_type=source_type,
    )
