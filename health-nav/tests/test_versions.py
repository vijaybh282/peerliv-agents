from __future__ import annotations

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from app.config import settings
from app.main import _trace_metadata
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState
from app.services import red_flags, trace_persistence, versions


def _state(**overrides) -> AgentState:
    return AgentState(request=ChatRequest(userId="u1", message="hello"), trace_id="t1", **overrides)


class VersionsBlockTests(unittest.TestCase):
    def setUp(self) -> None:
        versions.reset_for_tests()

    def tearDown(self) -> None:
        versions.reset_for_tests()

    def test_it_describes_the_build_models_rules_and_switches(self) -> None:
        with patch.object(settings, "git_sha", "abc1234"), patch.object(settings, "app_env", "dev"):
            block = versions.build_versions()

        self.assertEqual("abc1234", block["service"]["gitSha"])
        self.assertEqual("dev", block["service"]["environment"])
        self.assertEqual(settings.azure_openai_embedding_model, block["models"]["embeddingModel"])
        self.assertRegex(block["rules"]["safetyRules"], r"^[0-9a-f]{12}$")
        self.assertEqual(settings.semantic_topic_rerank_weight, block["settings"]["topicRerankWeight"])
        # Every on/off switch is recorded by environment variable name.
        self.assertIn("QUERY_TRANSLATION_ENABLED", block["switches"])
        self.assertIn("USE_HYBRID_SEARCH", block["switches"])
        self.assertIn("RAG_PEER_POSTS_ENABLED", block["switches"])

    def test_it_is_json_serialisable_and_holds_no_secrets(self) -> None:
        with (
            patch.object(settings, "azure_openai_api_key", "SECRET-KEY-123"),
            patch.object(settings, "qdrant_api_key", "SECRET-QDRANT-456"),
            patch.object(settings, "service_token", "SECRET-TOKEN-789"),
            patch.object(settings, "peerliv_internal_api_token", "SECRET-INTERNAL-000"),
        ):
            text = json.dumps(versions.build_versions())

        for secret in ("SECRET-KEY-123", "SECRET-QDRANT-456", "SECRET-TOKEN-789", "SECRET-INTERNAL-000"):
            self.assertNotIn(secret, text)

    def test_the_safety_rules_fingerprint_changes_when_the_lists_change(self) -> None:
        before = versions.build_versions()["rules"]["safetyRules"]
        versions.reset_for_tests()
        with patch.object(red_flags, "CRISIS_TERMS", (*red_flags.CRISIS_TERMS, "a brand new phrase")):
            after = versions.build_versions()["rules"]["safetyRules"]

        self.assertNotEqual(before, after)

    def test_the_fingerprint_is_stable_for_the_same_lists(self) -> None:
        first = versions.build_versions()["rules"]["safetyRules"]
        versions.reset_for_tests()

        self.assertEqual(first, versions.build_versions()["rules"]["safetyRules"])

    def test_the_prompt_is_fingerprinted(self) -> None:
        self.assertRegex(versions.build_versions()["rules"]["classifyPrompt"], r"^[0-9a-f]{12}$")

    def test_building_the_block_makes_no_network_call(self) -> None:
        with patch.object(versions, "_lookup_dynamic", side_effect=AssertionError("network on request path")):
            versions.build_versions()

    def test_a_translated_message_is_noted_without_storing_its_text(self) -> None:
        state = _state(source_script="DEVANAGARI", original_message="मुझे मदद चाहिए")

        block = versions.build_versions(state)

        self.assertEqual({"sourceScript": "DEVANAGARI", "translatedToEnglish": True}, block["language"])
        self.assertNotIn("मुझे", json.dumps(block, ensure_ascii=False))

    def test_an_untranslated_message_has_no_language_block(self) -> None:
        self.assertNotIn("language", versions.build_versions(_state()))


class DynamicVersionsTests(unittest.TestCase):
    def setUp(self) -> None:
        versions.reset_for_tests()
        self._lookup_on = patch.object(settings, "trace_version_lookup_enabled", True)
        self._lookup_on.start()

    def tearDown(self) -> None:
        versions.reset_for_tests()
        self._lookup_on.stop()

    def test_before_the_first_refresh_the_index_versions_are_unknown(self) -> None:
        block = versions.build_versions()

        self.assertIsNone(block["index"]["postsIndex"])
        self.assertIsNone(block["index"]["knowledgeBase"])

    def test_a_refresh_fills_in_the_index_and_knowledge_base_versions(self) -> None:
        found = {"postsIndex": "peerliv_peer_posts_v20261014094903", "knowledgeBase": "kb-3-abc"}
        with patch.object(versions, "_lookup_dynamic", return_value=found):
            asyncio.run(versions.refresh_dynamic())

        block = versions.build_versions()
        self.assertEqual("peerliv_peer_posts_v20261014094903", block["index"]["postsIndex"])
        self.assertEqual("kb-3-abc", block["index"]["knowledgeBase"])
        self.assertIsNotNone(block["index"]["refreshedAtEpoch"])

    def test_a_fresh_value_is_not_looked_up_again(self) -> None:
        with patch.object(versions, "_lookup_dynamic", return_value={"postsIndex": "v1", "knowledgeBase": "k1"}) as lookup:
            asyncio.run(versions.refresh_dynamic())
            asyncio.run(versions.refresh_dynamic())

        self.assertEqual(1, lookup.call_count)

    def test_force_looks_it_up_again(self) -> None:
        with patch.object(versions, "_lookup_dynamic", return_value={"postsIndex": "v1", "knowledgeBase": "k1"}) as lookup:
            asyncio.run(versions.refresh_dynamic())
            asyncio.run(versions.refresh_dynamic(force=True))

        self.assertEqual(2, lookup.call_count)

    def test_a_failed_refresh_never_raises_and_keeps_the_last_value(self) -> None:
        with patch.object(versions, "_lookup_dynamic", return_value={"postsIndex": "v1", "knowledgeBase": "k1"}):
            asyncio.run(versions.refresh_dynamic())
        with patch.object(versions, "_lookup_dynamic", side_effect=RuntimeError("qdrant down")):
            asyncio.run(versions.refresh_dynamic(force=True))

        self.assertEqual("v1", versions.build_versions()["index"]["postsIndex"])

    def test_the_lookup_resolves_the_alias_and_reads_the_knowledge_base_version(self) -> None:
        with (
            patch("app.prototypes.semantic_posts.qdrant_store.resolve_alias", return_value="posts_v2026"),
            patch("app.prototypes.trusted_knowledge.kb_version.current_kb_version", return_value="kb-1-x"),
        ):
            found = versions._lookup_dynamic()

        self.assertEqual({"postsIndex": "posts_v2026", "knowledgeBase": "kb-1-x"}, found)

    def test_a_plain_collection_with_no_alias_reports_its_own_name(self) -> None:
        with (
            patch("app.prototypes.semantic_posts.qdrant_store.resolve_alias", return_value=None),
            patch("app.prototypes.trusted_knowledge.kb_version.current_kb_version", return_value=None),
        ):
            found = versions._lookup_dynamic()

        self.assertEqual(settings.qdrant_posts_collection, found["postsIndex"])
        self.assertIsNone(found["knowledgeBase"])

    def test_one_failing_lookup_does_not_lose_the_other(self) -> None:
        with (
            patch("app.prototypes.semantic_posts.qdrant_store.resolve_alias", side_effect=RuntimeError("down")),
            patch("app.prototypes.trusted_knowledge.kb_version.current_kb_version", return_value="kb-1-x"),
        ):
            found = versions._lookup_dynamic()

        self.assertIsNone(found["postsIndex"])
        self.assertEqual("kb-1-x", found["knowledgeBase"])


class TraceIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        versions.reset_for_tests()

    def test_the_persisted_trace_metadata_carries_the_versions(self) -> None:
        metadata = trace_persistence._build_trace_metadata(_state())

        self.assertIn("versions", metadata)
        self.assertIn("service", metadata["versions"])

    def test_versions_come_first_so_a_size_cut_never_removes_them(self) -> None:
        state = _state(search_debug={"results": ["x" * 20000]}, tool_timings={"a": 1}, step_timings={"b": 2})

        persisted = trace_persistence._build_trace_metadata(state)
        response = _trace_metadata(state)

        self.assertEqual("versions", next(iter(persisted)))
        self.assertEqual("versions", next(iter(response)))
        # And in the serialised text, which is what a length limit actually cuts.
        self.assertLess(json.dumps(persisted).index('"versions"'), json.dumps(persisted).index('"searchDebug"'))

    def test_the_response_trace_metadata_carries_the_versions(self) -> None:
        self.assertIn("versions", _trace_metadata(_state()))

    def test_persisting_a_trace_sends_the_versions_and_refreshes_them_first(self) -> None:
        sent = {}

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def post(self, url, json=None, headers=None):
                sent["payload"] = json
                return MagicMock(raise_for_status=lambda: None)

        refresh = AsyncMock()
        with (
            patch.object(trace_persistence, "refresh_dynamic", refresh),
            patch.object(trace_persistence.httpx, "AsyncClient", FakeClient),
        ):
            asyncio.run(
                trace_persistence.persist_agent_trace(
                    ChatRequest(userId="u1", message="hello"),
                    "t1",
                    trace_persistence.utc_now(),
                    10,
                    result=_state(),
                )
            )

        refresh.assert_awaited_once()
        self.assertIn("versions", sent["payload"]["traceMetadata"])

    def test_a_failed_trace_without_a_result_still_persists(self) -> None:
        self.assertIsNone(trace_persistence._build_trace_metadata(None))


if __name__ == "__main__":
    unittest.main()
