from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx

from app.prototypes.trusted_knowledge import importer
from app.prototypes.trusted_knowledge.models import CATEGORY_BEHAVIOR, TrustedKnowledgeChunk

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "trusted_knowledge.py"

VALID = {
    "knowledge_id": "hba1c-basics",
    "condition": "diabetes",
    "category": "condition_basic",
    "title": "What is HbA1c",
    "chunk_text": "HbA1c is a blood test that reflects average blood sugar over about three months.",
    "source_name": "Example Health Authority",
    "source_url": "https://example.org/hba1c",
}


def _row(**overrides: str) -> dict[str, str]:
    return {**VALID, **overrides}


def _write(directory: str, name: str, content: str) -> str:
    path = Path(directory) / name
    path.write_text(content, encoding="utf-8")
    return str(path)


def _load_cli():
    spec = importlib.util.spec_from_file_location("trusted_knowledge_cli", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _csv(rows: list[dict[str, str]]) -> str:
    header = ",".join(importer.COLUMNS)
    lines = [header]
    for row in rows:
        lines.append(",".join('"' + row.get(column, "").replace('"', '""') + '"' for column in importer.COLUMNS))
    return "\n".join(lines) + "\n"


class LoadingTests(unittest.TestCase):
    def test_csv_with_bom_snake_case_headers_and_blank_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "in.csv"
            path.write_text("﻿" + _csv([VALID]) + ",,,,,,,,\n", encoding="utf-8")
            loaded = importer.load_rows(path)

        self.assertEqual([], loaded.file_errors)
        self.assertEqual(1, len(loaded.rows))
        self.assertEqual("hba1c-basics", loaded.rows[0].values["knowledge_id"])

    def test_json_list_and_items_wrapper_with_camel_case_keys(self) -> None:
        camel = {
            "knowledgeId": "a-1", "condition": "c", "category": "terminology", "title": "t",
            "chunkText": "x", "sourceName": "s", "sourceUrl": "https://e.org",
        }
        with tempfile.TemporaryDirectory() as tmp:
            as_list = importer.load_rows(_write(tmp, "a.json", json.dumps([camel])))
            wrapped = importer.load_rows(_write(tmp, "b.json", json.dumps({"items": [camel]})))

        for loaded in (as_list, wrapped):
            self.assertEqual("a-1", loaded.rows[0].values["knowledge_id"])
            self.assertEqual("x", loaded.rows[0].values["chunk_text"])

    def test_json_that_is_not_a_list_of_objects_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                importer.load_rows(_write(tmp, "bad.json", json.dumps({"items": "nope"})))

    def test_unknown_columns_are_a_file_error_so_nobody_assumes_a_status_was_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            content = _csv([VALID]).replace("source_license_notes", "source_license_notes,review_status")
            content = content.replace('""\n', '"","approved"\n')
            loaded = importer.load_rows(_write(tmp, "in.csv", content))

        self.assertTrue(any(error.startswith("unknown_columns:review_status") for error in loaded.file_errors))

    def test_unsupported_extension_and_empty_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xlsx = importer.load_rows(_write(tmp, "in.xlsx", ""))
            empty = importer.load_rows(_write(tmp, "empty.csv", ",".join(importer.COLUMNS) + "\n"))

        self.assertTrue(xlsx.file_errors[0].startswith("unsupported_file_type"))
        self.assertEqual(["no_rows_found"], empty.file_errors)


class ValidationTests(unittest.TestCase):
    def test_a_good_row_has_no_errors(self) -> None:
        self.assertEqual([], importer.validate_values(_row()))

    def test_every_missing_required_field_is_reported(self) -> None:
        errors = importer.validate_values({})
        for expected in (
            "missing_knowledge_id", "missing_condition", "missing_title", "missing_chunk_text",
            "missing_source_name", "missing_source_url", "unsupported_category",
        ):
            self.assertIn(expected, errors)

    def test_unknown_category_gives_one_clear_error_not_noise(self) -> None:
        errors = importer.validate_values(_row(category="not-a-category"))

        self.assertEqual(["unsupported_category"], errors)

    def test_every_category_the_indexer_knows_is_accepted(self) -> None:
        for category in CATEGORY_BEHAVIOR:
            with self.subTest(category=category):
                self.assertEqual([], importer.validate_values(_row(category=category)))

    def test_knowledge_id_must_be_a_stable_lowercase_slug(self) -> None:
        for bad in ("Bad Id!", "UPPER", "ab", "-leading", "has space"):
            with self.subTest(id=bad):
                self.assertIn("invalid_knowledge_id", importer.validate_values(_row(knowledge_id=bad)))
        for good in ("abc", "hba1c-basics", "red_flags.chest-pain.v2"):
            with self.subTest(id=good):
                self.assertNotIn("invalid_knowledge_id", importer.validate_values(_row(knowledge_id=good)))

    def test_source_url_must_be_http_or_https(self) -> None:
        for bad in ("ftp://example.org/x", "example.org/x", "not a url", "javascript:alert(1)"):
            with self.subTest(url=bad):
                self.assertIn("invalid_source_url", importer.validate_values(_row(source_url=bad)))

    def test_length_limits_match_the_database(self) -> None:
        errors = importer.validate_values(
            _row(title="t" * 241, source_name="s" * 161, condition="c" * 121,
                 chunk_text="x" * (importer.MAX_CHUNK_TEXT_LENGTH + 1))
        )
        for expected in ("title_too_long", "source_name_too_long", "condition_too_long", "chunk_text_too_long"):
            self.assertIn(expected, errors)

    def test_publish_date_is_checked(self) -> None:
        self.assertIn("invalid_source_published_at_utc", importer.validate_values(_row(source_published_at_utc="last week")))
        self.assertEqual([], importer.validate_values(_row(source_published_at_utc="2025-03-01")))

    def test_prohibited_medical_advice_is_rejected_using_the_indexers_rule(self) -> None:
        errors = importer.validate_values(_row(chunk_text="You should start metformin 500 mg tonight."))

        self.assertEqual(["prohibited_medical_advice"], errors)

    # The same samples are asserted in the .NET tests (ProhibitedContentRules_MatchThePythonIndexer).
    # If one side changes a rule, the matching test on the other side should fail.
    def test_prohibited_rules_agree_with_the_dotnet_api(self) -> None:
        samples = [
            ("ordinary educational text about sleep and routine", False),
            ("increase the dose", True),
            ("which medicine is best", True),
            ("a supplement can treat this", True),
            ("supplements can cure this", True),
            ("a meal plan for the week", True),
            ("fertility treatment: we recommend IVF", True),
        ]
        for text, expected in samples:
            with self.subTest(text=text):
                chunk = TrustedKnowledgeChunk.from_api({"title": "title", "chunkText": text})
                self.assertEqual(expected, bool(chunk.prohibited_reasons))

    def test_duplicate_ids_in_one_file_are_flagged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = importer.validate_file(_write(tmp, "in.csv", _csv([VALID, _row(title="Second")])))

        self.assertFalse(report.ok)
        self.assertEqual([], report.rows[0].errors)
        self.assertEqual(["duplicate_knowledge_id_in_file"], report.rows[1].errors)
        self.assertEqual(1, len(report.items))

    def test_validate_file_returns_api_shaped_items(self) -> None:
        row = _row(source_published_at_utc="2025-03-01", source_license_notes="CC BY 4.0")
        with tempfile.TemporaryDirectory() as tmp:
            report = importer.validate_file(_write(tmp, "in.csv", _csv([row, _row(knowledge_id="second-1")])))

        self.assertTrue(report.ok)
        first, second = report.items
        self.assertEqual("hba1c-basics", first["knowledgeId"])
        self.assertEqual("2025-03-01T00:00:00Z", first["sourcePublishedAtUtc"])
        self.assertEqual("CC BY 4.0", first["sourceLicenseNotes"])
        self.assertIsNone(second["sourcePublishedAtUtc"])
        self.assertIsNone(second["sourceLicenseNotes"])
        self.assertNotIn("reviewStatus", first)

    def test_batches_keep_order_and_size(self) -> None:
        items = [{"i": i} for i in range(250)]
        batches = importer.build_batches(items, 100)

        self.assertEqual([100, 100, 50], [len(b) for b in batches])
        self.assertEqual(items, [item for batch in batches for item in batch])
        with self.assertRaises(ValueError):
            importer.build_batches(items, 0)


# Captured at import time: several tests patch importer.make_client with a function that
# calls _client, which must keep using the real one.
_REAL_MAKE_CLIENT = importer.make_client


def _client(handler) -> httpx.AsyncClient:
    return _REAL_MAKE_CLIENT("https://api.test", transport=httpx.MockTransport(handler))


class ApiClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_import_sends_token_path_and_merges_batches_in_order(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            body = json.loads(request.content)
            rows = [{"knowledgeId": item["knowledgeId"], "outcome": "created", "errors": []} for item in body["items"]]
            return httpx.Response(200, json={"created": len(rows), "updated": 0, "unchanged": 0, "rejected": 0, "dryRun": body["dryRun"], "rows": rows})

        items = [{"knowledgeId": f"id-{i:03d}"} for i in range(150)]
        async with _client(handler) as client:
            result = await importer.import_chunks(client, items, dry_run=True)

        self.assertEqual(2, len(seen))
        self.assertEqual("/api/internal/ai/trusted-knowledge/import", seen[0].url.path)
        self.assertIn("x-service-token", seen[0].headers)
        self.assertTrue(json.loads(seen[0].content)["dryRun"])
        self.assertEqual(150, result["created"])
        self.assertEqual([i["knowledgeId"] for i in items], [r["knowledgeId"] for r in result["rows"]])

    async def test_review_sends_the_decision_and_optional_fields(self) -> None:
        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(200, json={"knowledgeId": "a-1", "reviewStatus": "approved"})

        async with _client(handler) as client:
            await importer.review_chunk(client, "a-1", "approve", "Dr Rao", refresh_in_days=90, notes="checked")

        self.assertEqual(
            {"knowledgeId": "a-1", "decision": "approve", "reviewer": "Dr Rao", "refreshInDays": 90, "notes": "checked"},
            captured,
        )
        with self.assertRaises(ValueError):
            async with _client(handler) as client:
                await importer.review_chunk(client, "a-1", "publish", "Dr Rao")

    async def test_list_follows_the_cursor(self) -> None:
        pages = {
            0: {"items": [{"knowledgeId": "a"}, {"knowledgeId": "b"}], "nextCursor": "2"},
            2: {"items": [{"knowledgeId": "c"}], "nextCursor": None},
        }

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=pages[int(request.url.params["offset"])])

        async with _client(handler) as client:
            items = await importer.list_chunks(client, "draft")

        self.assertEqual(["a", "b", "c"], [i["knowledgeId"] for i in items])

    async def test_api_errors_carry_status_detail_and_a_hint(self) -> None:
        cases = [
            (401, {}, "PEERLIV_INTERNAL_API_TOKEN"),
            (404, {"error": "Trusted knowledge chunk not found."}, "not found"),
            (422, {"error": "Chunk fails the content rules and cannot be approved.", "errors": ["prohibited_medical_advice"]}, "content rules"),
        ]
        for status, body, expected in cases:
            with self.subTest(status=status):
                async with _client(lambda request, s=status, b=body: httpx.Response(s, json=b)) as client:
                    with self.assertRaises(importer.ApiError) as ctx:
                        await importer.review_chunk(client, "a-1", "approve", "Dr Rao")
                self.assertEqual(status, ctx.exception.status)
                self.assertIn(expected, str(ctx.exception))
        self.assertEqual(["prohibited_medical_advice"], ctx.exception.errors)


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cli = _load_cli()

    def _run(self, *argv: str) -> tuple[int, str]:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = self.cli.main(list(argv))
        return code, buffer.getvalue()

    def test_template_has_the_columns(self) -> None:
        code, out = self._run("template")

        self.assertEqual(0, code)
        self.assertEqual(",".join(importer.COLUMNS), out.strip())

    def test_committed_template_matches_the_columns(self) -> None:
        template = (SCRIPT.parent / "trusted_knowledge_template.csv").read_text(encoding="utf-8").strip()

        self.assertEqual(",".join(importer.COLUMNS), template)

    def test_validate_exit_codes_and_row_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            good = _write(tmp, "good.csv", _csv([VALID]))
            bad = _write(tmp, "bad.csv", _csv([VALID, _row(knowledge_id="second-1", category="nope")]))
            good_code, _ = self._run("validate", good)
            bad_code, bad_out = self._run("validate", bad)

        self.assertEqual(0, good_code)
        self.assertEqual(1, bad_code)
        self.assertIn("row   2", bad_out)
        self.assertIn("unsupported_category", bad_out)

    def test_import_sends_nothing_when_the_file_has_errors(self) -> None:
        make_client = Mock()
        with tempfile.TemporaryDirectory() as tmp, patch.object(importer, "make_client", make_client):
            code, out = self._run("import", _write(tmp, "bad.csv", _csv([_row(category="nope")])))

        self.assertEqual(1, code)
        make_client.assert_not_called()
        self.assertIn("Nothing was sent", out)

    def test_import_dry_run_reports_and_does_not_claim_a_save(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={
                "created": 1, "updated": 0, "unchanged": 0, "rejected": 0, "dryRun": True,
                "rows": [{"knowledgeId": "hba1c-basics", "outcome": "would_create", "errors": []}],
            })

        with tempfile.TemporaryDirectory() as tmp, patch.object(importer, "make_client", lambda api_base=None: _client(handler)):
            code, out = self._run("import", _write(tmp, "in.csv", _csv([VALID])), "--dry-run")

        self.assertEqual(0, code)
        self.assertIn("DRY RUN", out)
        self.assertNotIn("Chunks are drafts", out)

    def test_import_exits_nonzero_when_the_api_rejects_a_row(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={
                "created": 0, "updated": 0, "unchanged": 0, "rejected": 1, "dryRun": False,
                "rows": [{"knowledgeId": "hba1c-basics", "outcome": "rejected", "errors": ["deprecated_use_a_new_knowledge_id"]}],
            })

        with tempfile.TemporaryDirectory() as tmp, patch.object(importer, "make_client", lambda api_base=None: _client(handler)):
            code, out = self._run("import", _write(tmp, "in.csv", _csv([VALID])))

        self.assertEqual(1, code)
        self.assertIn("deprecated_use_a_new_knowledge_id", out)

    def test_an_api_error_becomes_exit_code_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            importer, "make_client", lambda api_base=None: _client(lambda request: httpx.Response(401))
        ):
            code, _ = self._run("import", _write(tmp, "in.csv", _csv([VALID])))

        self.assertEqual(2, code)


class IndexCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cli = _load_cli()

    def _run(self, *argv: str) -> tuple[int, str]:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = self.cli.main(list(argv))
        return code, buffer.getvalue()

    def _chunk(self, **overrides) -> TrustedKnowledgeChunk:
        data = {
            "knowledgeId": "hba1c-basics", "condition": "diabetes", "category": "condition_basic",
            "title": "What is HbA1c", "chunkText": VALID["chunk_text"], "sourceName": "Example",
            "sourceUrl": "https://example.org", "reviewStatus": "approved",
            "reviewedAtUtc": "2026-01-01T00:00:00Z", "refreshDueAtUtc": "2099-01-01T00:00:00Z",
        }
        data.update(overrides)
        return TrustedKnowledgeChunk.from_api(data)

    def test_with_no_approved_chunks_qdrant_is_never_touched(self) -> None:
        index = Mock()
        with patch(
            "app.prototypes.trusted_knowledge.internal_api.fetch_indexable_trusted_chunks",
            new=AsyncMock(return_value=[]),
        ), patch("app.prototypes.trusted_knowledge.service.index_trusted_chunks", index):
            code, out = self._run("index")

        self.assertEqual(0, code)
        index.assert_not_called()
        self.assertIn("NOT touched", out)

    def test_dry_run_checks_but_does_not_index(self) -> None:
        index = Mock()
        with patch(
            "app.prototypes.trusted_knowledge.internal_api.fetch_indexable_trusted_chunks",
            new=AsyncMock(return_value=[self._chunk()]),
        ), patch("app.prototypes.trusted_knowledge.service.index_trusted_chunks", index):
            code, out = self._run("index", "--dry-run")

        self.assertEqual(0, code)
        index.assert_not_called()
        self.assertIn("DRY RUN", out)

    def test_a_failing_approved_chunk_stops_everything_before_qdrant(self) -> None:
        index = Mock()
        bad = self._chunk(knowledgeId="bad-1", chunkText="You should start metformin 500 mg tonight.")
        with patch(
            "app.prototypes.trusted_knowledge.internal_api.fetch_indexable_trusted_chunks",
            new=AsyncMock(return_value=[self._chunk(), bad]),
        ), patch("app.prototypes.trusted_knowledge.service.index_trusted_chunks", index):
            code, out = self._run("index")

        self.assertEqual(1, code)
        index.assert_not_called()
        self.assertIn("bad-1", out)

    def test_approved_chunks_are_indexed_with_a_full_rebuild(self) -> None:
        index = Mock(return_value={"indexed": 1, "collection": "peerliv_trusted_knowledge", "vectorSize": 1536})
        with patch(
            "app.prototypes.trusted_knowledge.internal_api.fetch_indexable_trusted_chunks",
            new=AsyncMock(return_value=[self._chunk()]),
        ), patch("app.prototypes.trusted_knowledge.service.index_trusted_chunks", index):
            code, out = self._run("index")

        self.assertEqual(0, code)
        index.assert_called_once()
        self.assertTrue(index.call_args.kwargs["recreate_collection"])
        self.assertIn("Indexed 1 chunk(s)", out)


if __name__ == "__main__":
    unittest.main()
