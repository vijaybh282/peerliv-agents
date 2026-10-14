from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

from app.config import settings
from app.prototypes.semantic_posts.models import IndexablePost, SemanticPostResult
from app.prototypes.semantic_posts.plain_text import make_excerpt, normalize_text
from app.prototypes.semantic_posts.text import build_post_embedding_text

LONG_BODY = (
    "<p>I was diagnosed with PCOS two years ago.</p> " + "Filler sentence about daily routine. " * 40
    + "<p>The thing that finally helped my cycles was inositol, taken consistently for six months.</p>"
)


def _post(body: str = LONG_BODY, excerpt: str = "") -> IndexablePost:
    return IndexablePost(
        post_id="1",
        title="What helped my irregular cycles",
        body=body,
        excerpt=excerpt or body[:600],
        community_id="pcos",
        community_name="PCOS",
        category_id=1,
        category_name="PCOS",
        tags=["cycles", "inositol"],
        created_at="2026-06-01T00:00:00Z",
    )


class PlainTextTests(unittest.TestCase):
    def test_tags_entities_and_whitespace_are_removed(self) -> None:
        self.assertEqual("Tom & Jerry said hi", normalize_text("<p>Tom &amp;  Jerry</p>\n<b>said</b> hi"))
        self.assertEqual("", normalize_text(None))

    def test_a_short_excerpt_is_unchanged(self) -> None:
        self.assertEqual("Short text.", make_excerpt("<p>Short text.</p>"))

    def test_a_long_excerpt_is_cut_at_a_word_boundary_with_an_ellipsis(self) -> None:
        text = make_excerpt("word " * 200, max_chars=50)

        self.assertTrue(text.endswith("..."))
        self.assertLessEqual(len(text), 53)
        self.assertNotIn("  ", text)
        self.assertTrue(text[:-3].endswith("word"))


class EmbeddingTextTests(unittest.TestCase):
    def test_the_whole_body_is_embedded_not_just_the_excerpt(self) -> None:
        text = build_post_embedding_text(_post())

        self.assertIn("inositol, taken consistently for six months", text)

    def test_the_excerpt_is_only_a_fallback_when_there_is_no_body(self) -> None:
        text = build_post_embedding_text(_post(body="", excerpt="<p>Only an excerpt</p>"))

        self.assertIn("Post: Only an excerpt", text)

    def test_title_community_and_tags_are_part_of_the_text(self) -> None:
        text = build_post_embedding_text(_post())

        self.assertIn("Title: What helped my irregular cycles", text)
        self.assertIn("Community: PCOS", text)
        self.assertIn("Tags: cycles, inositol", text)

    def test_html_never_reaches_the_embedding_input(self) -> None:
        self.assertNotIn("<", build_post_embedding_text(_post()))


class ReplyTextTests(unittest.TestCase):
    def _post_with_replies(self) -> IndexablePost:
        return replace(_post(), reply_text="<p>Inositol helped my cycles</p> | Cutting sugar too")

    def test_replies_are_not_embedded_by_default(self) -> None:
        with patch.object(settings, "index_post_replies", False):
            text = build_post_embedding_text(self._post_with_replies())

        self.assertNotIn("Replies:", text)
        self.assertNotIn("Cutting sugar", text)

    def test_replies_are_embedded_as_plain_text_when_enabled(self) -> None:
        with patch.object(settings, "index_post_replies", True):
            text = build_post_embedding_text(self._post_with_replies())

        self.assertIn("Replies: Inositol helped my cycles | Cutting sugar too", text)
        self.assertNotIn("<", text)

    def test_a_post_without_replies_is_unchanged_when_enabled(self) -> None:
        with patch.object(settings, "index_post_replies", True):
            self.assertNotIn("Replies:", build_post_embedding_text(_post()))

    def test_the_api_field_is_read(self) -> None:
        post = IndexablePost.from_api({"postId": "9", "title": "t", "replyText": "a reply"})

        self.assertEqual("a reply", post.reply_text)

    def test_reply_text_is_never_stored_for_display(self) -> None:
        payload = self._post_with_replies().payload

        self.assertNotIn("replyText", payload)
        self.assertNotIn("Cutting sugar", str(payload))


class StoredPayloadTests(unittest.TestCase):
    def test_the_stored_excerpt_is_plain_text_and_bounded(self) -> None:
        excerpt = _post().payload["excerpt"]

        self.assertNotIn("<", excerpt)
        self.assertLessEqual(len(excerpt), 403)

    def test_results_from_older_points_with_html_are_cleaned_when_read(self) -> None:
        result = SemanticPostResult.from_qdrant({"postId": "1", "excerpt": "<p>Old &amp; raw</p>"}, 0.5)

        self.assertEqual("Old & raw", result.excerpt)


if __name__ == "__main__":
    unittest.main()
