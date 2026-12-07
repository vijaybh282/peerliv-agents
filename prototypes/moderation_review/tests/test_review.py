import shutil
import tempfile
import unittest
from pathlib import Path

from moderation_review import graph as graph_module
from moderation_review.service import AlreadyClaimed, NotWaiting, open_service

SAFE = "I switched to a gentle cleanser and my skin is calmer."
RISKY = "Cinnamon cures diabetes, so stop your medication. zebra-marker-7731"
SPAM = "Buy now with my discount code at https://example.com"
CRISIS = "Some nights I feel there is no reason to live."


class ReviewTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.data_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.data_dir, ignore_errors=True)

    def open(self, **kwargs):
        return open_service(self.data_dir, **kwargs)

    def checkpoint_bytes(self) -> bytes:
        return b"".join(path.read_bytes() for path in self.data_dir.glob("checkpoints.db*"))


class RoutingTests(ReviewTestCase):
    def test_a_confident_decision_is_applied_without_a_person(self) -> None:
        with self.open() as service:
            approved = service.submit("1", SAFE)
            removed = service.submit("2", SPAM)

            self.assertEqual(("done", "approve", "auto"), (approved.status, approved.final, approved.decided_by))
            self.assertEqual(("done", "remove"), (removed.status, removed.final))
            self.assertEqual([("decision", "approve")], service.store.effects("1"))

    def test_an_unsure_decision_pauses_with_no_effect_yet(self) -> None:
        with self.open() as service:
            review = service.submit("1", RISKY)

            self.assertEqual("waiting", review.status)
            self.assertEqual("flag", review.question["proposed"])
            self.assertEqual([], service.store.effects("1"))

    def test_an_unknown_decision_from_the_classifier_goes_to_a_person(self) -> None:
        with self.open(classifier=lambda text: {"decision": "publish_it", "confidence": 1.0}) as service:
            review = service.submit("1", SAFE)

            self.assertEqual(("waiting", "manual_review"), (review.status, review.proposed))

    def test_a_crisis_post_alerts_at_once_and_then_waits(self) -> None:
        with self.open() as service:
            review = service.submit("1", CRISIS)

            self.assertEqual("waiting", review.status)
            self.assertEqual([("urgent_alert", "crisis")], service.store.effects("1"))


class PauseAndResumeTests(ReviewTestCase):
    def test_a_paused_review_survives_a_restart(self) -> None:
        with self.open() as service:
            service.submit("1", RISKY)

        with self.open() as service:  # a new connection and a newly compiled graph
            self.assertEqual("waiting", service.status("1").status)
            review = service.answer("1", "remove", "asha")

            self.assertEqual(("done", "remove", "asha"), (review.status, review.final, review.decided_by))
            self.assertEqual([("decision", "remove")], service.store.effects("1"))

    def test_resume_does_not_classify_again_or_repeat_the_alert(self) -> None:
        calls: list[str] = []

        def counting(text: str):
            calls.append(text)
            return graph_module.rule_classifier(text)

        with self.open(classifier=counting) as service:
            service.submit("1", CRISIS)
            service.answer("1", "crisis_escalate", "asha")

            self.assertEqual(1, len(calls))
            self.assertEqual(
                [("urgent_alert", "crisis"), ("decision", "crisis_escalate")],
                service.store.effects("1"),
            )

    def test_the_interrupted_node_runs_again_from_the_start_on_resume(self) -> None:
        # The LangGraph behaviour the graph is designed around: interrupt() is reached twice.
        real = graph_module.interrupt
        reached: list[int] = []

        def counting_interrupt(payload):
            reached.append(1)
            return real(payload)

        graph_module.interrupt = counting_interrupt
        self.addCleanup(setattr, graph_module, "interrupt", real)

        with self.open() as service:
            service.submit("1", RISKY)
            self.assertEqual(1, len(reached))
            service.answer("1", "approve", "asha")

            self.assertEqual(2, len(reached))

    def test_submitting_again_does_not_restart_the_review(self) -> None:
        with self.open() as service:
            service.submit("1", RISKY)
            service.answer("1", "remove", "asha")

            again = service.submit("1", RISKY)

            self.assertEqual(("done", "remove"), (again.status, again.final))
            self.assertEqual([("decision", "remove")], service.store.effects("1"))


class SafetyTests(ReviewTestCase):
    def test_a_second_answer_is_refused_and_changes_nothing(self) -> None:
        with self.open() as service:
            service.submit("1", RISKY)
            service.answer("1", "remove", "asha")

            with self.assertRaises(NotWaiting):
                service.answer("1", "approve", "ben")

            self.assertEqual([("decision", "remove")], service.store.effects("1"))

    def test_two_moderators_cannot_both_claim_a_waiting_review(self) -> None:
        with self.open() as service:
            service.submit("1", RISKY)
            # Asha's request has claimed the review and not finished yet.
            self.assertTrue(service.store.claim_review("post-1", "remove", "asha"))

            with self.assertRaises(AlreadyClaimed):
                service.answer("1", "approve", "ben")

            self.assertEqual("remove", service.answer("1", "remove", "asha").final, "her own retry still works")

    def test_an_invalid_decision_or_unknown_post_is_refused(self) -> None:
        with self.open() as service:
            service.submit("1", RISKY)

            with self.assertRaises(ValueError):
                service.answer("1", "flag", "asha")
            with self.assertRaises(NotWaiting):
                service.answer("404", "approve", "asha")
            self.assertEqual("waiting", service.status("1").status)

    def test_a_failure_after_the_effect_is_recovered_without_doing_it_twice(self) -> None:
        with self.open() as service:
            record = service.store.record_effect

            def record_then_crash(key, post_id, kind, value):
                record(key, post_id, kind, value)
                raise ConnectionError("process died after the effect, before the checkpoint")

            service.store.record_effect = record_then_crash
            with self.assertRaises(ConnectionError):
                service.submit("1", SAFE)

        with self.open() as service:
            self.assertEqual("stalled", service.status("1").status)
            review = service.recover("1")

            self.assertEqual(("done", "approve"), (review.status, review.final))
            self.assertEqual([("decision", "approve")], service.store.effects("1"))

    def test_member_text_never_reaches_the_checkpoint_database(self) -> None:
        with self.open() as service:
            service.submit("1", RISKY)
            service.answer("1", "remove", "asha")

        stored = self.checkpoint_bytes()
        self.assertIn(b"misinformation", stored, "the check reads the right files")
        self.assertNotIn(b"zebra-marker-7731", stored)
        self.assertNotIn(b"Cinnamon", stored)

    def test_forget_removes_the_checkpoints_and_the_text(self) -> None:
        with self.open() as service:
            service.submit("1", RISKY)

            service.forget("1")

            self.assertEqual("unknown", service.status("1").status)
            with self.assertRaises(KeyError):
                service.store.post_body("1")


if __name__ == "__main__":
    unittest.main()
