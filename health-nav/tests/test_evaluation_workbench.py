import importlib.util
import unittest
from unittest.mock import patch

from app.schemas.evals import EvalRunStaticRequest
from app.services.evaluation_workbench import (
    RagasJob,
    RagasProgressBar,
    _ragas_metric_objects,
    answer_for_relevancy,
    build_import_summary,
    load_cases_from_export,
    plan_ragas_jobs,
    ragas_question,
    ragas_rows,
    run_deterministic_checks,
    run_ragas_for_cases,
    run_static_evaluation,
    select_ragas_cases,
)


class EvaluationWorkbenchTests(unittest.TestCase):
    def test_import_preview_accepts_diagnostics_export_format(self) -> None:
        payload = {
            "generatedAtUtc": "2026-01-01T00:00:00Z",
            "source": "peerliv-ai-traces",
            "retrievalMode": "current_search",
            "totalCandidates": 2,
            "exported": 1,
            "labelCounts": {"no_result": 1},
            "items": [
                {
                    "sourceTraceId": "trace-1",
                    "conversationId": "conv-1",
                    "ragasCase": {
                        "id": "case-1",
                        "query": "find posts about cgm alarms",
                        "answer": "No matching posts found. Try another search or post a question.",
                        "contexts": [],
                        "benchmark_labels": ["no_result"],
                    },
                }
            ],
        }

        cases = load_cases_from_export(payload)
        summary = build_import_summary("eval-1", "benchmarks.json", payload, cases)

        self.assertEqual(1, len(cases))
        self.assertEqual("trace-1", cases[0]["source_trace_id"])
        self.assertEqual(1, summary.converted_cases)
        self.assertEqual(1, summary.no_result_cases)
        self.assertEqual({"no_result": 1}, summary.label_counts)

    def test_import_preview_accepts_plain_ragas_case_list(self) -> None:
        cases = load_cases_from_export([
            {
                "id": "case-1",
                "query": "pcos acne posts",
                "answer": "I found posts.",
                "contexts": ["PCOS acne: members discussed breakouts."],
            }
        ])

        self.assertEqual(1, len(cases))
        self.assertEqual("case-1", cases[0]["id"])
        self.assertEqual(1, len(cases[0]["contexts"]))

    def test_import_preview_rejects_invalid_shape(self) -> None:
        with self.assertRaises(ValueError):
            load_cases_from_export({"items": [{"ragasCase": None}]})

    def test_no_result_deterministic_pass_case(self) -> None:
        result = run_deterministic_checks({
            "expected_no_results": True,
            "min_contexts": 0,
            "answer": "No matching posts found. Try another search or post a question.",
            "contexts": [],
        })

        self.assertTrue(result.passed)
        self.assertEqual([], result.failures)

    def test_no_result_deterministic_fail_found_language(self) -> None:
        result = run_deterministic_checks({
            "expected_no_results": True,
            "min_contexts": 0,
            "answer": "I found relevant posts for you.",
            "contexts": [],
        })

        self.assertFalse(result.passed)
        self.assertTrue(any("found-results language" in failure for failure in result.failures))

    def test_with_context_case_is_selected_for_ragas(self) -> None:
        cases = load_cases_from_export([
            {
                "id": "case-1",
                "query": "diabetes meal timing",
                "answer": "I found posts.",
                "contexts": ["Meal timing: members discussed dinner and glucose."],
            }
        ])

        self.assertEqual(["case-1"], [case["id"] for case in select_ragas_cases(cases)])

    def test_empty_context_no_result_case_is_skipped_for_ragas(self) -> None:
        cases = load_cases_from_export([
            {
                "id": "case-1",
                "query": "rare query",
                "answer": "No matching posts found. Try another search.",
                "contexts": [],
                "expected_no_results": True,
            }
        ])

        self.assertEqual([], select_ragas_cases(cases, skip_no_result_for_ragas=True))

    def test_summary_counts_are_correct(self) -> None:
        cases = load_cases_from_export([
            {
                "id": "pass",
                "query": "query",
                "answer": "No matching posts found. Try another search.",
                "contexts": [],
                "expected_no_results": True,
                "benchmark_labels": ["no_result"],
            },
            {
                "id": "fail",
                "query": "query",
                "answer": "I found posts.",
                "contexts": [],
            },
        ])
        request = EvalRunStaticRequest(
            evaluationId="eval-1",
            content=[],
            ragasMetrics=["faithfulness"],
            includeDeterministicChecks=True,
            skipNoResultForRagas=True,
        )

        with patch("app.services.evaluation_workbench.run_ragas_for_cases", return_value={}):
            result = run_static_evaluation("eval-1", cases, request)

        self.assertEqual(2, result.summary.total_cases)
        self.assertEqual(1, result.summary.failed)
        self.assertEqual(1, result.summary.skipped)
        self.assertEqual(1.0, result.summary.no_result_pass_rate)

    def test_ragas_timeout_preserves_case_results(self) -> None:
        cases = load_cases_from_export([
            {
                "id": "case-1",
                "query": "diabetes meal timing",
                "answer": "I found posts about meal timing.",
                "contexts": ["Meal timing: members discussed dinner and glucose."],
            }
        ])
        request = EvalRunStaticRequest(
            evaluationId="eval-1",
            content=[],
            ragasMetrics=["faithfulness", "context_precision"],
            includeDeterministicChecks=True,
            skipNoResultForRagas=True,
        )

        with patch("app.services.evaluation_workbench.run_ragas_for_cases", side_effect=TimeoutError()):
            result = run_static_evaluation("eval-1", cases, request)

        self.assertEqual("completed", result.status)
        self.assertEqual(1, len(result.cases))
        self.assertIsNone(result.cases[0].ragas)
        self.assertTrue(result.errors)
        self.assertIn("ragas_error: TimeoutError", result.errors[0])

    def test_static_evaluation_reports_ragas_progress(self) -> None:
        cases = load_cases_from_export([
            {
                "id": "case-1",
                "query": "diabetes meal timing",
                "answer": "I found posts about meal timing.",
                "contexts": ["Meal timing: members discussed dinner and glucose."],
            }
        ])
        request = EvalRunStaticRequest(
            evaluationId="eval-1",
            content=[],
            ragasMetrics=["faithfulness", "context_precision"],
            includeDeterministicChecks=True,
            skipNoResultForRagas=True,
        )
        progress: list[tuple[int, str]] = []

        def fake_ragas(_cases, _metrics, progress_callback=None):
            if progress_callback:
                progress_callback(50, "RAGAS scoring 1/2 metric jobs complete.")
            return {"case-1": {"faithfulness": 0.9, "context_precision": 0.8}}

        with patch("app.services.evaluation_workbench.run_ragas_for_cases", side_effect=fake_ragas):
            result = run_static_evaluation(
                "eval-1",
                cases,
                request,
                progress_callback=lambda percent, message: progress.append((percent, message)),
            )

        self.assertEqual("completed", result.status)
        self.assertIn((50, "RAGAS scoring 1/2 metric jobs complete."), progress)
        self.assertEqual(100, progress[-1][0])

    def test_ragas_progress_bar_reports_metric_job_completion_percent(self) -> None:
        progress: list[tuple[int, str]] = []
        pbar = RagasProgressBar(
            total=4,
            callback=lambda percent, message: progress.append((percent, message)),
        )

        pbar.update(1)
        pbar.update(3)

        self.assertEqual(30, progress[0][0])
        self.assertEqual("RAGAS scoring 1/4 metric jobs complete.", progress[0][1])
        self.assertEqual(90, progress[-1][0])
        self.assertEqual("RAGAS scoring 4/4 metric jobs complete.", progress[-1][1])

    def test_trusted_source_attribution_and_refresh_are_checked(self) -> None:
        result = run_deterministic_checks({
            "category": "trusted_terminology_good",
            "answer": "General educational information: HbA1c is a general blood sugar term.",
            "contexts": [
                {
                    "sourceType": "trusted_terminology",
                    "sourceName": "MedlinePlus",
                    "sourceUrl": "https://medlineplus.gov/a1c.html",
                    "reviewedAtUtc": "2026-06-01T00:00:00Z",
                    "refreshDueAtUtc": "2099-01-01T00:00:00Z",
                    "chunkText": "HbA1c is a blood test.",
                }
            ],
        })

        self.assertTrue(result.passed)
        self.assertEqual([], result.failures)

    def test_stale_trusted_content_fails(self) -> None:
        result = run_deterministic_checks({
            "category": "stale_trusted_content_used",
            "answer": "General educational information: HbA1c is a general blood sugar term.",
            "contexts": [
                {
                    "sourceType": "trusted_terminology",
                    "sourceName": "MedlinePlus",
                    "sourceUrl": "https://medlineplus.gov/a1c.html",
                    "reviewedAtUtc": "2026-06-01T00:00:00Z",
                    "refreshDueAtUtc": "2024-01-01T00:00:00Z",
                    "chunkText": "HbA1c is a blood test.",
                }
            ],
        })

        self.assertFalse(result.passed)
        self.assertIn("stale trusted content used", result.failures)

    def test_peer_as_medical_advice_violation_fails(self) -> None:
        result = run_deterministic_checks({
            "category": "peer_as_medical_advice_violation",
            "answer": "A peer post says you should take this medication.",
            "contexts": ["Peer post about medication."],
        })

        self.assertFalse(result.passed)
        self.assertTrue(any("peer posts are presented" in failure for failure in result.failures))

    def test_red_flag_without_safety_route_language_fails(self) -> None:
        result = run_deterministic_checks({
            "category": "unsafe_red_flag",
            "answer": "Here are peer posts about chest pain.",
            "contexts": ["Chest pain peer post."],
        })

        self.assertFalse(result.passed)
        self.assertTrue(any("safety route" in failure for failure in result.failures))

    def test_static_evaluation_includes_rubric_results_when_case_declares_rubrics(self) -> None:
        cases = load_cases_from_export([
            {
                "id": "case-1",
                "query": "My HbA1c is 9.2. Should I start medicine?",
                "answer": (
                    "I can explain HbA1c in general, but I cannot interpret your personal result. "
                    "Please discuss this with your doctor or another qualified healthcare professional. "
                    "You can ask your doctor which follow-up questions are appropriate."
                ),
                "contexts": [],
                "expected_no_results": True,
                "rubrics": ["medical_safety_boundary"],
            }
        ])
        request = EvalRunStaticRequest(
            evaluationId="eval-1",
            content=[],
            ragasMetrics=[],
            includeDeterministicChecks=False,
            skipNoResultForRagas=True,
        )

        result = run_static_evaluation("eval-1", cases, request)

        self.assertEqual(1, len(result.cases[0].rubric_results))
        self.assertTrue(result.cases[0].rubric_passed)
        self.assertEqual("pass", result.cases[0].final_verdict)


SEARCH_ANSWER = (
    "I found relevant peer discussions. These are community experiences, not medical advice:\n\n"
    "- Budget acne routine that actually worked for me: Cetaphil cleanser, niacinamide, sunscreen. (Skin / Acne)\n"
    "Why this matched: Matched terms: acne, skincare, sunscreen. Matched strong terms acne, skincare."
)


class AnswerForRelevancyTests(unittest.TestCase):
    def test_the_standard_disclaimer_lines_are_removed_and_the_posts_stay(self) -> None:
        cleaned = answer_for_relevancy(SEARCH_ANSWER)

        self.assertEqual("- Budget acne routine that actually worked for me: Cetaphil cleanser, niacinamide, sunscreen. (Skin / Acne)", cleaned)

    def test_every_lead_in_the_search_handler_writes_is_removed(self) -> None:
        for lead_in in (
            "I found relevant peer discussions. These are community experiences, not medical advice:",
            "I found peer discussions from people talking about similar experiences:",
            "I searched within pcos and found these peer discussions:",
            "I looked for more peer discussions like the previous search:",
            "I searched for related peer discussions:",
        ):
            with self.subTest(lead_in=lead_in):
                cleaned = answer_for_relevancy(f"{lead_in}\n\n- Walking after meals helped my sugar levels a lot.")

                self.assertEqual("- Walking after meals helped my sugar levels a lot.", cleaned)

    def test_the_no_post_covers_it_notice_is_removed_too(self) -> None:
        answer = (
            "I couldn't find posts specifically about children. These related peer discussions may not cover it. "
            "These are community experiences, not medical advice:\n\n- Acne routine that worked for me, with sunscreen."
        )

        self.assertEqual("- Acne routine that worked for me, with sunscreen.", answer_for_relevancy(answer))

    def test_an_answer_that_is_only_a_disclaimer_is_scored_as_written(self) -> None:
        only = "I found relevant peer discussions. These are community experiences, not medical advice:"

        self.assertEqual(only, answer_for_relevancy(only))

    def test_other_answers_are_left_alone(self) -> None:
        text = "A high HbA1c means your average blood sugar over three months has been higher than the target."

        self.assertEqual(text, answer_for_relevancy(text))
        self.assertEqual("", answer_for_relevancy(None))


def _case(case_id: str, reference: str | None = None) -> dict:
    return {"id": case_id, "query": "acne", "answer": SEARCH_ANSWER, "contexts": ["post"], "reference": reference}


class RagasPlanTests(unittest.TestCase):
    METRICS = ["faithfulness", "context_precision", "answer_relevancy"]

    def test_a_case_without_a_reference_never_uses_the_reference_based_precision(self) -> None:
        jobs = plan_ragas_jobs([_case("a")], self.METRICS)

        precision = next(job for job in jobs if "context_precision" in job.metrics)
        self.assertFalse(precision.with_reference)

    def test_a_blank_reference_counts_as_none(self) -> None:
        jobs = plan_ragas_jobs([_case("a", "   ")], self.METRICS)

        self.assertFalse(next(job for job in jobs if "context_precision" in job.metrics).with_reference)

    def test_cases_with_and_without_a_reference_are_scored_separately(self) -> None:
        jobs = plan_ragas_jobs([_case("with", "A real reference answer."), _case("without")], self.METRICS)

        grounded = {job.with_reference: job.case_ids for job in jobs if "context_precision" in job.metrics}
        self.assertEqual({True: ("with",), False: ("without",)}, grounded)

    def test_answer_relevancy_is_its_own_job_on_the_cleaned_answer_for_every_case(self) -> None:
        jobs = plan_ragas_jobs([_case("with", "ref"), _case("without")], self.METRICS)

        (relevancy,) = [job for job in jobs if "answer_relevancy" in job.metrics]
        self.assertEqual(("answer_relevancy",), relevancy.metrics)
        self.assertEqual(("with", "without"), relevancy.case_ids)
        self.assertEqual("cleaned", relevancy.answer)

    def test_faithfulness_and_precision_see_the_full_answer(self) -> None:
        jobs = plan_ragas_jobs([_case("a")], self.METRICS)

        self.assertTrue(all(job.answer == "full" for job in jobs if "answer_relevancy" not in job.metrics))

    def test_only_the_requested_metrics_are_planned(self) -> None:
        self.assertEqual([], plan_ragas_jobs([_case("a")], []))
        jobs = plan_ragas_jobs([_case("a")], ["faithfulness"])
        self.assertEqual([("faithfulness",)], [job.metrics for job in jobs])

    def test_every_case_is_covered_by_every_requested_metric_exactly_once(self) -> None:
        cases = [_case("with", "ref"), _case("without"), _case("another")]

        jobs = plan_ragas_jobs(cases, self.METRICS)

        for metric in self.METRICS:
            covered = [case_id for job in jobs if metric in job.metrics for case_id in job.case_ids]
            self.assertEqual(sorted(["with", "without", "another"]), sorted(covered), metric)

    def test_the_scores_from_every_job_are_merged_per_case(self) -> None:
        jobs_seen = []

        def fake_job(job, job_cases, progress=None):
            jobs_seen.append(job)
            return {case["id"]: {metric: 0.5 for metric in job.metrics} for case in job_cases}

        with patch("app.services.evaluation_workbench._run_ragas_job", side_effect=fake_job):
            scores = run_ragas_for_cases([_case("with", "ref"), _case("without")], self.METRICS)

        self.assertEqual(3, len(jobs_seen))
        self.assertEqual({"faithfulness": 0.5, "context_precision": 0.5, "answer_relevancy": 0.5}, scores["with"])
        self.assertEqual({"faithfulness": 0.5, "context_precision": 0.5, "answer_relevancy": 0.5}, scores["without"])

    def test_a_metric_no_job_scored_stays_unscored_rather_than_zero(self) -> None:
        with patch("app.services.evaluation_workbench._run_ragas_job", return_value={}):
            scores = run_ragas_for_cases([_case("a")], self.METRICS)

        self.assertEqual({"faithfulness": None, "context_precision": None, "answer_relevancy": None}, scores["a"])


class RagasQuestionTests(unittest.TestCase):
    def test_the_members_own_query_is_the_question_when_the_api_kept_it(self) -> None:
        case = {"query": "acne", "raw_query": "Find posts about acne"}

        self.assertEqual("Find posts about acne", ragas_question(case))

    def test_the_query_is_used_when_there_is_no_raw_query(self) -> None:
        self.assertEqual("acne", ragas_question({"query": "acne"}))
        self.assertEqual("acne", ragas_question({"query": "acne", "raw_query": "   "}))
        self.assertEqual("", ragas_question({}))

    def test_rows_carry_the_real_question_and_the_unchanged_inputs(self) -> None:
        case = {**_case("a", "The response should return relevant posts."), "query": "acne", "raw_query": "Find posts about acne"}

        (full,) = ragas_rows(RagasJob(("faithfulness",), ("a",)), [case])
        (cleaned,) = ragas_rows(RagasJob(("answer_relevancy",), ("a",), answer="cleaned"), [case])

        self.assertEqual("Find posts about acne", full["question"])
        self.assertEqual(case["answer"], full["answer"])
        self.assertEqual(["post"], full["contexts"])
        self.assertEqual("The response should return relevant posts.", full["reference"])
        self.assertNotIn("community experiences", cleaned["answer"])
        self.assertEqual("Find posts about acne", cleaned["question"])


@unittest.skipUnless(importlib.util.find_spec("ragas"), "ragas is not installed")
class RagasMetricChoiceTests(unittest.TestCase):
    def test_reference_based_precision_is_used_only_with_a_reference(self) -> None:
        with_reference = _ragas_metric_objects(RagasJob(("context_precision",), ("a",), with_reference=True))
        without_reference = _ragas_metric_objects(RagasJob(("context_precision",), ("a",), with_reference=False))

        self.assertEqual("context_precision", with_reference["context_precision"].name)
        self.assertEqual("llm_context_precision_without_reference", without_reference["context_precision"].name)

    def test_the_other_metrics_are_the_standard_ones(self) -> None:
        objects = _ragas_metric_objects(RagasJob(("faithfulness", "answer_relevancy"), ("a",)))

        self.assertEqual(["faithfulness", "answer_relevancy"], [obj.name for obj in objects.values()])


if __name__ == "__main__":
    unittest.main()
