import importlib.util
import unittest
from unittest.mock import patch

from app.config import settings
from app.schemas.evals import EvalRunStaticRequest
from app.services.evaluation_workbench import (
    RagasJob,
    RagasProgressBar,
    _ragas_metric_objects,
    answer_for_relevancy,
    build_case_result,
    build_import_summary,
    distinct_case_groups,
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

        def fake_ragas(_cases, _metrics, progress_callback=None, notes=None):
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

    def test_the_match_explanation_is_removed_when_it_follows_the_post_on_the_same_line(self) -> None:
        # How the search handler really writes it: after the community, on the post's own line.
        answer = (
            "I found relevant peer discussions. These are community experiences, not medical advice:\n\n"
            "- Back acne help: Benzoyl peroxide body wash. (Skin / Acne) Why this matched: Matched terms: acne, "
            "dermatologist. Community match is preferred. Deterministic relevance score 16.\n"
            "- Fungal acne: Tiny uniform bumps. (Skin / Acne) [semantic] Why this matched: Matched terms: acne."
        )

        cleaned = answer_for_relevancy(answer)

        self.assertEqual(
            "- Back acne help: Benzoyl peroxide body wash. (Skin / Acne)\n"
            "- Fungal acne: Tiny uniform bumps. (Skin / Acne) [semantic]",
            cleaned,
        )
        self.assertNotIn("Why this matched", cleaned)
        self.assertNotIn("relevance score", cleaned)

    def test_other_answers_are_left_alone(self) -> None:
        text = "A high HbA1c means your average blood sugar over three months has been higher than the target."

        self.assertEqual(text, answer_for_relevancy(text))
        self.assertEqual("", answer_for_relevancy(None))


def _case(case_id: str, reference: str | None = None) -> dict:
    return {"id": case_id, "query": "acne", "answer": SEARCH_ANSWER, "contexts": ["post"], "reference": reference}


class RagasPlanTests(unittest.TestCase):
    METRICS = ["faithfulness", "context_precision", "answer_relevancy"]

    def setUp(self) -> None:
        # These tests are about the RAGAS path, so they ask for RAGAS's context_precision explicitly.
        patcher = patch.object(settings, "workbench_precision_judge", "ragas")
        patcher.start()
        self.addCleanup(patcher.stop)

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

    def test_faithfulness_and_relevancy_are_one_job_on_the_cleaned_answer_for_every_case(self) -> None:
        jobs = plan_ragas_jobs([_case("with", "ref"), _case("without")], self.METRICS)

        (cleaned,) = [job for job in jobs if "answer_relevancy" in job.metrics]
        self.assertEqual(("faithfulness", "answer_relevancy"), cleaned.metrics)
        self.assertEqual(("with", "without"), cleaned.case_ids)
        self.assertEqual("cleaned", cleaned.answer)

    def test_faithfulness_never_sees_the_apps_own_match_lines(self) -> None:
        jobs = plan_ragas_jobs([_case("a")], ["faithfulness"])

        self.assertEqual([("faithfulness",)], [job.metrics for job in jobs])
        self.assertEqual("cleaned", jobs[0].answer)

    def test_precision_still_sees_the_full_answer(self) -> None:
        jobs = plan_ragas_jobs([_case("a")], self.METRICS)

        precision_jobs = [job for job in jobs if "context_precision" in job.metrics]
        self.assertTrue(precision_jobs)
        self.assertTrue(all(job.answer == "full" and job.metrics == ("context_precision",) for job in precision_jobs))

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


def _scripted_job(table: dict[str, dict[str, list[float | None]]], seen: list | None = None):
    """A stand-in for _run_ragas_job that returns scripted per-sample scores for each (case, metric)."""

    def fake(job, job_cases, progress=None):
        if seen is not None:
            seen.append((job, [case["id"] for case in job_cases]))
        out = {}
        for case in job_cases:
            base, _, index = case["id"].rpartition("#sample")
            out[case["id"]] = {metric: table[base][metric][int(index)] for metric in job.metrics}
        return out

    return fake


def _search_case(case_id: str, query: str = "find posts about acne", contexts=("post one", "post two")) -> dict:
    return {"id": case_id, "query": query, "answer": SEARCH_ANSWER, "contexts": list(contexts), "reference": ""}


class DistinctCaseTests(unittest.TestCase):
    def test_identical_cases_are_grouped_in_first_seen_order(self) -> None:
        cases = [_search_case("a1"), _search_case("b", "find posts about sleep"), _search_case("a2"), _search_case("a3")]

        groups = distinct_case_groups(cases)

        self.assertEqual([["a1", "a2", "a3"], ["b"]], [[case["id"] for case in group] for group in groups])

    def test_a_different_input_is_a_different_case(self) -> None:
        base = _search_case("x")
        variants = [
            {**base, "id": "q", "query": "find posts about sleep"},
            {**base, "id": "answer", "answer": "A different answer."},
            {**base, "id": "contexts", "contexts": ["post one"]},
            {**base, "id": "reference", "reference": "The response should list posts."},
            {**base, "id": "raw", "raw_query": "Search posts about acne."},
        ]

        self.assertEqual(len(variants) + 1, len(distinct_case_groups([base, *variants])))

    def test_the_members_real_query_decides_sameness_not_the_normalized_keyword(self) -> None:
        one = {**_search_case("a"), "query": "acne", "raw_query": "Find posts about acne"}
        two = {**_search_case("b"), "query": "acne", "raw_query": "Search posts about acne."}

        self.assertEqual(2, len(distinct_case_groups([one, two])))


class SampledScoringTests(unittest.TestCase):
    METRICS = ["faithfulness", "context_precision", "answer_relevancy"]

    def setUp(self) -> None:
        patcher = patch.object(settings, "workbench_precision_judge", "ragas")
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, cases, table, *, samples=3, notes=None, seen=None):
        with patch("app.services.evaluation_workbench._run_ragas_job", side_effect=_scripted_job(table, seen)):
            return run_ragas_for_cases(cases, self.METRICS, notes=notes, samples=samples)

    @staticmethod
    def _flat(a, p, r):
        return {"faithfulness": a, "context_precision": p, "answer_relevancy": r}

    def test_identical_cases_are_scored_once_and_share_the_result(self) -> None:
        cases = [_search_case("a1"), _search_case("a2"), _search_case("a3"), _search_case("b", "find posts about sleep")]
        table = {
            "a1": self._flat([0.9] * 3, [0.6, 0.7, 0.8], [0.5] * 3),
            "b": self._flat([0.8] * 3, [0.2] * 3, [0.4] * 3),
        }
        seen: list = []

        scores = self._run(cases, table, seen=seen)

        scored_ids = {sample_id for _, ids in seen for sample_id in ids}
        self.assertEqual(6, len(scored_ids), "two distinct cases, three samples each")
        self.assertTrue(all(sample_id.startswith(("a1#", "b#")) for sample_id in scored_ids))
        self.assertEqual(scores["a1"], scores["a2"])
        self.assertEqual(scores["a1"], scores["a3"])
        self.assertEqual({"faithfulness": 0.9, "context_precision": 0.7, "answer_relevancy": 0.5}, scores["a1"])
        self.assertEqual({"faithfulness": 0.8, "context_precision": 0.2, "answer_relevancy": 0.4}, scores["b"])

    def test_only_the_original_case_ids_come_back(self) -> None:
        cases = [_search_case("a1"), _search_case("a2")]
        table = {"a1": self._flat([0.9] * 3, [0.7] * 3, [0.5] * 3)}

        scores = self._run(cases, table, notes=(notes := {}))

        self.assertEqual({"a1", "a2"}, set(scores))
        self.assertTrue(all("#sample" not in case_id for case_id in [*scores, *notes]))

    def test_samples_that_disagree_widely_add_a_note_to_every_case_in_the_group(self) -> None:
        cases = [_search_case("a1"), _search_case("a2"), _search_case("b", "find posts about sleep")]
        table = {
            "a1": self._flat([0.9] * 3, [0.2, 0.9, 0.7], [0.5] * 3),
            "b": self._flat([0.9] * 3, [0.8, 0.82, 0.78], [0.5] * 3),
        }

        self._run(cases, table, notes=(notes := {}))

        self.assertEqual({"a1", "a2"}, set(notes))
        self.assertEqual(1, len(notes["a1"]))
        self.assertIn("context_precision varied between runs (0.20 to 0.90)", notes["a1"][0])
        self.assertIn("mean of 3", notes["a1"][0])
        self.assertEqual(notes["a1"], notes["a2"])

    def test_a_small_spread_is_not_flagged(self) -> None:
        table = {"a1": self._flat([0.9, 0.95, 0.85], [0.7, 0.9, 0.8], [0.5, 0.6, 0.55])}

        self._run([_search_case("a1")], table, notes=(notes := {}))

        self.assertEqual({}, notes)

    def test_a_missing_sample_is_left_out_of_the_mean(self) -> None:
        table = {"a1": self._flat([None, 0.5, 0.7], [None, None, None], [0.4, None, None])}

        scores = self._run([_search_case("a1")], table, notes=(notes := {}))

        self.assertEqual(0.6, scores["a1"]["faithfulness"])
        self.assertIsNone(scores["a1"]["context_precision"], "no sample scored: unscored, not zero")
        self.assertEqual(0.4, scores["a1"]["answer_relevancy"])
        self.assertEqual({}, notes, "a single scored sample has no spread to report")

    def test_one_sample_turns_averaging_off(self) -> None:
        table = {"a1": self._flat([0.9], [0.3], [0.5])}
        seen: list = []

        scores = self._run([_search_case("a1")], table, samples=1, notes=(notes := {}), seen=seen)

        self.assertEqual({"faithfulness": 0.9, "context_precision": 0.3, "answer_relevancy": 0.5}, scores["a1"])
        self.assertEqual({}, notes)
        self.assertEqual({"a1#sample0"}, {sample_id for _, ids in seen for sample_id in ids})

    def test_the_sample_count_comes_from_settings_when_not_given(self) -> None:
        table = {"a1": self._flat([0.9, 0.9], [0.7, 0.7], [0.5, 0.5])}
        seen: list = []

        with patch.object(settings, "workbench_ragas_samples", 2):
            with patch("app.services.evaluation_workbench._run_ragas_job", side_effect=_scripted_job(table, seen)):
                run_ragas_for_cases([_search_case("a1")], self.METRICS)

        self.assertEqual({"a1#sample0", "a1#sample1"}, {sample_id for _, ids in seen for sample_id in ids})


class TopicalPrecisionInTheWorkbenchTests(unittest.TestCase):
    """context_precision is the topical judge's share of on-topic posts, not a RAGAS score."""

    METRICS = ["faithfulness", "context_precision", "answer_relevancy"]
    JUDGE = "app.services.evaluation_workbench.judge_posts"

    def _run(self, cases, verdicts_for, *, metrics=None, notes=None, ragas_table=None):
        """Run with the judge scripted by ``verdicts_for(query, posts)`` and RAGAS scripted by ``ragas_table``."""
        judged: list = []
        ragas_seen: list = []

        async def fake_judge(query, posts, **_):
            judged.append((query, list(posts)))
            return verdicts_for(query, posts)

        table = ragas_table or {}

        def fake_job(job, job_cases, progress=None):
            ragas_seen.append(job)
            out = {}
            for case in job_cases:
                base = case["id"].rpartition("#sample")[0]
                out[case["id"]] = {metric: table.get(base, {}).get(metric, 0.8) for metric in job.metrics}
            return out

        with patch(self.JUDGE, side_effect=fake_judge), patch(
            "app.services.evaluation_workbench._run_ragas_job", side_effect=fake_job
        ):
            scores = run_ragas_for_cases(cases, metrics or self.METRICS, notes=notes, samples=3)
        return scores, judged, ragas_seen

    def test_ragas_never_sees_context_precision_by_default(self) -> None:
        _, _, ragas_seen = self._run([_search_case("a")], lambda q, p: [True, True])

        self.assertTrue(ragas_seen)
        self.assertTrue(all("context_precision" not in job.metrics for job in ragas_seen))

    def test_the_score_is_the_share_of_on_topic_posts(self) -> None:
        scores, _, _ = self._run([_search_case("a")], lambda q, p: [True, False])

        self.assertEqual(0.5, scores["a"]["context_precision"])
        self.assertEqual(0.8, scores["a"]["faithfulness"])
        self.assertEqual(["faithfulness", "context_precision", "answer_relevancy"], list(scores["a"]))

    def test_the_judge_gets_the_members_real_question_and_the_posts(self) -> None:
        case = {**_search_case("a"), "query": "acne", "raw_query": "Find posts about acne"}

        _, judged, _ = self._run([case], lambda q, p: [True, True])

        self.assertEqual([("Find posts about acne", ["post one", "post two"])], judged)

    def test_identical_cases_are_judged_once_and_not_sampled(self) -> None:
        cases = [_search_case("a1"), _search_case("a2"), _search_case("b", "find posts about sleep")]

        scores, judged, _ = self._run(cases, lambda q, p: [True, False])

        self.assertEqual(2, len(judged))
        self.assertEqual(scores["a1"], scores["a2"])

    def test_a_low_score_names_the_off_topic_posts(self) -> None:
        case = _search_case(
            "a", "find posts about sleep issues",
            contexts=("Sleep tips: I use a routine", "Thyroid fatigue: so tired", "Diabetes burnout: done", "Meds: side effects"),
        )

        self._run([case], lambda q, p: [True, False, False, False], notes=(notes := {}))

        (note,) = notes["a"]
        self.assertIn("3 of 4", note)
        self.assertIn("Thyroid fatigue", note)
        self.assertIn("Diabetes burnout", note)
        self.assertIn("Meds", note)
        self.assertNotIn("Sleep tips", note)

    def test_more_than_three_off_topic_posts_are_summarised(self) -> None:
        case = _search_case("a", contexts=tuple(f"Off {n}: x" for n in range(5)))

        self._run([case], lambda q, p: [False] * 5, notes=(notes := {}))

        self.assertIn("and 2 more", notes["a"][0])

    def test_a_good_score_adds_no_note(self) -> None:
        self._run([_search_case("a")], lambda q, p: [True, True], notes=(notes := {}))

        self.assertEqual({}, notes)

    def test_posts_without_a_verdict_leave_the_metric_unscored_not_zero(self) -> None:
        scores, _, _ = self._run([_search_case("a")], lambda q, p: [None, None], notes=(notes := {}))

        self.assertIsNone(scores["a"]["context_precision"])
        self.assertEqual({}, notes)

    def test_asking_only_for_precision_runs_no_ragas_job(self) -> None:
        scores, judged, ragas_seen = self._run([_search_case("a")], lambda q, p: [True, True], metrics=["context_precision"])

        self.assertEqual({"a": {"context_precision": 1.0}}, scores)
        self.assertEqual([], ragas_seen)
        self.assertEqual(1, len(judged))

    def test_not_asking_for_precision_never_calls_the_judge(self) -> None:
        _, judged, _ = self._run([_search_case("a")], lambda q, p: [True], metrics=["faithfulness"])

        self.assertEqual([], judged)

    def test_the_ragas_setting_restores_the_old_scoring(self) -> None:
        with patch.object(settings, "workbench_precision_judge", "ragas"):
            _, judged, ragas_seen = self._run([_search_case("a")], lambda q, p: [True, True])

        self.assertEqual([], judged)
        self.assertTrue(any("context_precision" in job.metrics for job in ragas_seen))


class SampleNotesReachTheResultTests(unittest.TestCase):
    NOTE = "context_precision varied between runs (0.20 to 0.90); the score shown is the mean of 3."

    def _case(self) -> dict:
        return load_cases_from_export([{"id": "case-1", "query": "acne", "answer": SEARCH_ANSWER, "contexts": ["post one"]}])[0]

    def test_a_note_is_shown_as_a_warning_on_the_case(self) -> None:
        result = build_case_result(self._case(), ["faithfulness"], {"faithfulness": 0.9}, True, True, [self.NOTE])

        self.assertIn(self.NOTE, result.deterministic.warnings)

    def test_no_note_means_no_extra_warning(self) -> None:
        result = build_case_result(self._case(), ["faithfulness"], {"faithfulness": 0.9}, True, True)

        self.assertNotIn(self.NOTE, result.deterministic.warnings)

    def test_run_static_evaluation_passes_the_notes_to_the_case(self) -> None:
        cases = [self._case()]
        request = EvalRunStaticRequest(evaluationId="eval-1", content=[], ragasMetrics=["faithfulness"])

        def fake_ragas(_cases, _metrics, progress_callback=None, notes=None):
            notes["case-1"] = [self.NOTE]
            return {"case-1": {"faithfulness": 0.9}}

        with patch("app.services.evaluation_workbench.run_ragas_for_cases", side_effect=fake_ragas):
            result = run_static_evaluation("eval-1", cases, request)

        self.assertIn(self.NOTE, result.cases[0].deterministic.warnings)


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
