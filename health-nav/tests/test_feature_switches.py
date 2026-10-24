from __future__ import annotations

import asyncio
import importlib
import os
import re
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import app.config as config
from app import feature_switches
from app.config import settings
from app.nodes.handlers import _format_dual_lane_response, handle_intent
from app.prototypes.semantic_posts import rebuild
from app.prototypes.semantic_posts.cache import clear_semantic_search_caches
from app.prototypes.semantic_posts.models import SemanticPostResult
from app.prototypes.semantic_posts.service import semantic_search_posts_with_diagnostics
from app.prototypes.trusted_knowledge.models import TrustedKnowledgeResult
from app.prototypes.trusted_knowledge.service import trusted_search_with_diagnostics
from app.routers.semantic_posts import list_switches
from app.schemas.chat import ChatRequest
from app.schemas.state import AgentState
from app.services.search_mode_policy import SearchConfig, SearchMode, choose_search_mode
from app.services.versions import build_versions, reset_for_tests
from app.tools.community_tools import search_posts

DOC = (Path(__file__).resolve().parents[1] / "FEATURE_SWITCHES.md").read_text(encoding="utf-8")
# Booleans in Settings that are not feature switches: transport security and a sub-option of the sync.
NOT_SWITCHES = {"mcp_verify_ssl", "internal_api_verify_ssl", "post_sync_on_startup"}


class RegistryMatchesRealityTests(unittest.TestCase):
    def test_every_boolean_setting_is_either_registered_or_deliberately_excluded(self) -> None:
        booleans = {name for name, kind in config.Settings.__annotations__.items() if kind in (bool, "bool")}
        registered = {switch.attr for switch in feature_switches.SWITCHES}

        self.assertEqual(set(), booleans - registered - NOT_SWITCHES, "a new on/off setting needs a registry entry and a row in FEATURE_SWITCHES.md")
        self.assertEqual(set(), registered - booleans, "registered switches that are not boolean settings")

    def test_names_are_unique_and_the_environment_variable_matches_the_attribute(self) -> None:
        envs = [switch.env for switch in feature_switches.SWITCHES]
        self.assertEqual(len(envs), len(set(envs)))
        for switch in feature_switches.SWITCHES:
            self.assertEqual(switch.attr.upper(), switch.env, switch.env)

    def test_registered_defaults_are_the_real_defaults(self) -> None:
        names = [switch.env for switch in feature_switches.SWITCHES]
        original_settings, original_class = config.settings, config.Settings
        try:
            with patch.dict(os.environ), patch("dotenv.load_dotenv", return_value=False):
                for name in names:
                    os.environ.pop(name, None)
                fresh = importlib.reload(config).Settings
                for switch in feature_switches.SWITCHES:
                    with self.subTest(switch=switch.env):
                        self.assertEqual(switch.default, getattr(fresh, switch.attr))
        finally:
            # Put the original objects back: modules that imported `settings` earlier keep using them.
            config.settings, config.Settings = original_settings, original_class

    def test_the_runbook_lists_every_switch_with_its_default(self) -> None:
        for switch in feature_switches.SWITCHES:
            with self.subTest(switch=switch.env):
                row = re.search(rf"\| `{switch.env}` \| ([^|]+) \|", DOC)
                self.assertIsNotNone(row, f"{switch.env} is missing from FEATURE_SWITCHES.md")
                stated = row.group(1).strip().lower()
                self.assertTrue(stated.startswith("on" if switch.default else "off"), f"{switch.env}: doc says {stated!r}")

    def test_every_switch_says_what_happens_when_it_is_off(self) -> None:
        for switch in feature_switches.SWITCHES:
            self.assertTrue(switch.controls.strip() and switch.when_off.strip(), switch.env)

    def test_the_effective_list_reflects_a_changed_value(self) -> None:
        with patch.object(settings, "use_hybrid_search", True):
            entry = next(e for e in feature_switches.effective() if e["name"] == "USE_HYBRID_SEARCH")

        self.assertEqual((True, False, True), (entry["value"], entry["default"], entry["changedFromDefault"]))

    def test_every_trace_records_the_switch_values(self) -> None:
        reset_for_tests()
        switches = build_versions()["switches"]
        reset_for_tests()

        self.assertEqual({s.env for s in feature_switches.SWITCHES}, set(switches))


class EndpointTests(unittest.TestCase):
    def test_it_lists_the_switches_for_a_valid_token(self) -> None:
        with patch("app.routers.semantic_posts._validate_service_token"):
            body = asyncio.run(list_switches("token"))

        self.assertEqual(len(feature_switches.SWITCHES), len(body["switches"]))
        self.assertIn("RAG_PEER_POSTS_ENABLED", [s["name"] for s in body["switches"]])

    def test_it_requires_a_service_token(self) -> None:
        from starlette.exceptions import HTTPException

        with patch.object(settings, "service_token", "right"), patch.object(settings, "app_env", "prod"):
            with self.assertRaises(HTTPException) as context:
                asyncio.run(list_switches("wrong"))

        self.assertEqual(401, context.exception.status_code)


def _post(post_id: str, title: str, excerpt: str, score: float) -> SemanticPostResult:
    return SemanticPostResult(
        post_id=post_id, title=title, excerpt=excerpt, community_id="pcos", community_name="PCOS", category_id=1,
        category_name="PCOS", tags=[], created_at="2026-06-01T00:00:00Z", status="published", visibility="public", score=score,
    )


class PeerPostsSwitchTests(unittest.TestCase):
    def test_the_policy_turns_search_off_for_every_kind_of_request(self) -> None:
        off = SearchConfig(use_hybrid_search=True, semantic_enabled=False)
        for query in ("find posts about hair loss", "pcos", "what did people say about metformin"):
            with self.subTest(query=query):
                decision = choose_search_mode(query, "search_posts", None, off)
                self.assertEqual(SearchMode.NONE, decision.searchMode)
                self.assertEqual("switched_off", decision.queryType)

    def test_with_it_on_the_policy_still_searches(self) -> None:
        on = SearchConfig(use_hybrid_search=False, semantic_enabled=True)

        self.assertNotEqual(SearchMode.NONE, choose_search_mode("find posts about hair loss", "search_posts", None, on).searchMode)

    def test_a_safety_route_still_wins_over_the_switch(self) -> None:
        off = SearchConfig(use_hybrid_search=False, semantic_enabled=False)
        decision = choose_search_mode("chest pain", "search_posts", {"redFlagCategory": "chest_pain", "safetyRouteUsed": True, "retrievalSkippedForSafety": True}, off)

        self.assertEqual("safety_route", decision.queryType)

    def test_an_explicit_search_makes_no_retrieval_call_and_says_why(self) -> None:
        with (
            patch.object(settings, "rag_peer_posts_enabled", False),
            patch("app.prototypes.semantic_posts.service.embed_query", side_effect=AssertionError("embedded")),
            patch("app.prototypes.semantic_posts.service.search_posts", side_effect=AssertionError("searched")),
            patch("app.prototypes.semantic_posts.internal_api.fetch_current_search", side_effect=AssertionError("keyword")),
        ):
            result = asyncio.run(search_posts("find posts about hair loss", None))

        self.assertEqual("disabled", result.status)
        self.assertEqual([], result.items)
        self.assertIn("switched off", result.text)
        self.assertNotIn("No matching posts", result.text)

    def test_the_handler_tells_the_member_instead_of_saying_nothing_matched(self) -> None:
        state = AgentState(
            request=ChatRequest(userId="u1", message="find posts about hair loss"), trace_id="t1", intent="search_posts",
        )
        with patch.object(settings, "rag_peer_posts_enabled", False):
            result = asyncio.run(handle_intent(state))

        self.assertIn("switched off", result["response_text"])
        self.assertNotIn("could not find", result["response_text"].lower())

    def test_the_educational_answer_drops_the_peer_section_with_the_switch_off(self) -> None:
        text = _format_dual_lane_response([], None)

        self.assertNotIn("Related peer discussions", text)


class TrustedLibrarySwitchTests(unittest.TestCase):
    def test_off_means_no_embedding_call_and_no_results(self) -> None:
        with (
            patch.object(settings, "rag_trusted_knowledge_enabled", False),
            patch("app.prototypes.trusted_knowledge.service.embed_query", side_effect=AssertionError("embedded")),
        ):
            response = trusted_search_with_diagnostics(query="what is hba1c")

        self.assertEqual([], response.items)

    def test_the_answer_says_the_library_is_switched_off_and_keeps_the_peer_section(self) -> None:
        peer = MagicMock()
        with patch("app.nodes.handlers._search_text", return_value="- A post"), patch("app.nodes.handlers._has_search_results", return_value=True):
            text = _format_dual_lane_response([], peer, trusted_switched_off=True)

        self.assertIn("temporarily switched off", text)
        self.assertNotIn("I do not have an approved", text)
        self.assertNotIn("try again in a moment", text)
        self.assertIn("Related peer discussions", text)

    def test_with_it_on_an_empty_library_still_says_no_approved_article(self) -> None:
        self.assertIn("I do not have an approved", _format_dual_lane_response([], None))


class RefreshDateSwitchTests(unittest.TestCase):
    def _search(self, enforce: bool):
        expired = TrustedKnowledgeResult(
            knowledge_id="old", condition="diabetes", category="terminology", title="What HbA1c means",
            chunk_text="HbA1c is a blood test.", source_name="MedlinePlus", source_url="https://x.example",
            reviewed_at_utc="2024-01-01T00:00:00Z", refresh_due_at_utc="2025-01-01T00:00:00Z", review_status="approved",
            source_type="trusted_terminology", trust_level="trusted_education", allowed_answer_behavior="terminology_explanation",
            score=0.8,
        )
        with (
            patch.object(settings, "rag_trusted_enforce_refresh_date", enforce),
            patch("app.prototypes.trusted_knowledge.service.embed_query", return_value=[0.1]),
            patch("app.prototypes.trusted_knowledge.service.search_chunks", return_value=[expired]),
        ):
            return trusted_search_with_diagnostics(query="what does hba1c mean")

    def test_expired_articles_are_hidden_when_enforced(self) -> None:
        self.assertEqual([], self._search(True).items)

    def test_expired_articles_return_when_enforcement_is_off(self) -> None:
        self.assertEqual(["old"], [i.knowledge_id for i in self._search(False).items])


class DedupeSwitchTests(unittest.TestCase):
    def _search(self, dedupe: bool):
        clear_semantic_search_caches()
        copies = [_post("1", "Same post", "Same opening text", 0.7), _post("2", "Same post", "Same opening text", 0.6)]
        with (
            patch.object(settings, "semantic_dedupe_results", dedupe),
            patch.object(settings, "semantic_validate_posts", False),
            patch("app.prototypes.semantic_posts.service.embed_query", return_value=[0.1]),
            patch("app.prototypes.semantic_posts.service.search_posts", return_value=copies),
        ):
            return semantic_search_posts_with_diagnostics(query="pcos help", top_k=5, community_id="pcos")

    def test_copies_are_shown_once_by_default(self) -> None:
        self.assertEqual(["1"], [p.post_id for p in self._search(True).items])

    def test_copies_both_appear_when_switched_off(self) -> None:
        self.assertEqual(["1", "2"], [p.post_id for p in self._search(False).items])


class PostSyncSwitchTests(unittest.TestCase):
    def _run_lifespan(self, enabled: bool) -> MagicMock:
        from app import main

        loop = MagicMock(side_effect=lambda **kwargs: asyncio.sleep(3600))

        async def run():
            with (
                patch.object(settings, "post_sync_enabled", enabled),
                patch.object(main, "check_langsmith_connectivity", AsyncMock()),
                patch.object(main, "refresh_dynamic", AsyncMock()),
                patch("app.prototypes.semantic_posts.sync.run_sync_loop", loop),
            ):
                async with main.lifespan(main.app):
                    await asyncio.sleep(0)

        asyncio.run(run())
        return loop

    def test_the_background_job_starts_only_when_enabled(self) -> None:
        self.assertEqual(1, self._run_lifespan(True).call_count)

    def test_it_does_not_start_when_switched_off(self) -> None:
        self.assertEqual(0, self._run_lifespan(False).call_count)


class RollbackTests(unittest.TestCase):
    def _rollback(self, *, live, versions, to=None):
        with (
            patch.object(rebuild, "resolve_alias", return_value=live),
            patch.object(rebuild, "list_versioned_collections", return_value=versions),
            patch.object(rebuild, "swap_alias") as swap,
            patch.object(rebuild, "clear_semantic_search_caches") as clear,
        ):
            result = rebuild.rollback_rebuild("posts", to=to)
        return result, swap, clear

    def test_it_returns_to_the_version_the_last_rebuild_replaced(self) -> None:
        result, swap, clear = self._rollback(live="posts_v3", versions=["posts_v1", "posts_v2", "posts_v3"])

        swap.assert_called_once_with("posts", "posts_v2")
        clear.assert_called_once()
        self.assertEqual(("posts_v2", "posts_v3"), (result["live"], result["previous"]))

    def test_a_named_version_can_be_chosen(self) -> None:
        result, swap, _ = self._rollback(live="posts_v3", versions=["posts_v1", "posts_v2", "posts_v3"], to="posts_v1")

        swap.assert_called_once_with("posts", "posts_v1")

    def test_rolling_back_twice_rolls_forward_again(self) -> None:
        result, swap, _ = self._rollback(live="posts_v2", versions=["posts_v2", "posts_v3"])

        swap.assert_called_once_with("posts", "posts_v3")

    def test_unknown_or_already_live_versions_are_refused(self) -> None:
        for to in ("other_collection", "posts_v3"):
            with self.subTest(to=to):
                with self.assertRaises(ValueError):
                    self._rollback(live="posts_v3", versions=["posts_v2", "posts_v3"], to=to)

    def test_nothing_to_roll_back_to_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            self._rollback(live="posts_v1", versions=["posts_v1"])

    def test_a_plain_collection_with_no_alias_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            self._rollback(live=None, versions=[])


if __name__ == "__main__":
    unittest.main()
