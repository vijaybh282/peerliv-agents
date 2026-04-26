import unittest

from app.nodes.classify import _is_medical_boundary_request
from app.services.use_cases import detect_priority_use_case, intent_for_use_case


class PriorityUseCaseTests(unittest.TestCase):
    def test_newly_diagnosed_routes_to_community_entry(self) -> None:
        use_case = detect_priority_use_case(
            "I was just diagnosed with diabetes and do not know where to start"
        )

        self.assertEqual("newly_diagnosed", use_case)
        self.assertEqual("find_community", intent_for_use_case(use_case))

    def test_experience_search_routes_to_post_search(self) -> None:
        use_case = detect_priority_use_case(
            "Has anyone else dealt with PCOS hair fall?"
        )

        self.assertEqual("experience_search", use_case)
        self.assertEqual("search_posts", intent_for_use_case(use_case))

    def test_emotional_support_routes_to_post_search(self) -> None:
        use_case = detect_priority_use_case(
            "I am struggling today and need support"
        )

        self.assertEqual("emotional_support", use_case)
        self.assertEqual("search_posts", intent_for_use_case(use_case))

    def test_first_post_help_routes_to_rewrite(self) -> None:
        use_case = detect_priority_use_case(
            "I do not know what to write for my first post"
        )

        self.assertEqual("first_post_help", use_case)
        self.assertEqual("rewrite_post", intent_for_use_case(use_case))

    def test_community_entry_routes_to_find_community(self) -> None:
        use_case = detect_priority_use_case("Which community should I post in?")

        self.assertEqual("community_entry", use_case)
        self.assertEqual("find_community", intent_for_use_case(use_case))

    def test_diagnosed_with_is_not_treated_as_diagnosis_request(self) -> None:
        self.assertFalse(
            _is_medical_boundary_request(
                "I was recently diagnosed with Hashimotos and feel lost"
            )
        )
        self.assertTrue(_is_medical_boundary_request("Can you diagnose me?"))


if __name__ == "__main__":
    unittest.main()
