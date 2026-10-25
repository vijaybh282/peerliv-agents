from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from xml.sax.saxutils import escape

import httpx

from app.prototypes.trusted_knowledge import importer, medlineplus
from app.prototypes.trusted_knowledge.medlineplus import (
    PresetTopic,
    Topic,
    build_rows,
    explain_prohibited,
    find_topics,
    knowledge_id,
    latest_file_date,
    load_preset,
    parse_topics,
    split_into_parts,
    summary_to_text,
)
from shared.communities import KNOWN_COMMUNITY_SLUGS

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
FILE = "mplus_topics_2026-10-24.xml"


def _topic_xml(topic_id: str, title: str, html: str, *, language: str = "English") -> str:
    return (
        f'<health-topic meta-desc="x" title="{escape(title)}" url="https://medlineplus.gov/t{topic_id}.html" '
        f'id="{topic_id}" language="{language}" date-created="01/01/2020">'
        f"<also-called>Other</also-called><full-summary>{escape(html)}</full-summary>"
        f'<group url="https://medlineplus.gov/g.html" id="1">Skin, Hair and Nails</group>'
        f'<site title="s" url="https://example.org"><organization>Org</organization></site>'
        f"</health-topic>"
    )


def _xml(*topics: str) -> bytes:
    body = "\n".join(topics)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE health-topics PUBLIC "-//NLM//DTD health-topics //EN" "https://medlineplus.gov/xml/mplus_topics.dtd">\n'
        f'<health-topics total="{len(topics)}" date-generated="10/24/2026 02:30:36">\n{body}\n</health-topics>'
    ).encode("utf-8")


STRESS_HTML = (
    "<p>Stress is how your <a href=\"https://medlineplus.gov/x.html\">brain</a> and body respond.</p>\n"
    "<ul>\n<li>Feeling worried</li>\n<li>Trouble sleeping</li>\n</ul>\n"
    "<p>Talk to a health care provider if it lasts.</p>\n"
    '<p class="">NIH: National Institute of Mental Health</p>'
)


def _preset(*items: tuple[str, str, str]) -> list[PresetTopic]:
    return [PresetTopic(topic_id=i, title=t, condition=c, community="general") for i, t, c in items]


class SummaryTextTests(unittest.TestCase):
    def test_paragraphs_bullets_and_links_become_plain_text(self) -> None:
        text = summary_to_text(STRESS_HTML)

        self.assertEqual(
            "Stress is how your brain and body respond.\n\n- Feeling worried\n- Trouble sleeping\n\n"
            "Talk to a health care provider if it lasts.",
            text,
        )

    def test_the_trailing_nih_credit_line_is_dropped(self) -> None:
        self.assertNotIn("NIH:", summary_to_text(STRESS_HTML))

    def test_an_nih_line_in_the_middle_is_kept(self) -> None:
        text = summary_to_text("<p>NIH: funds research.</p><p>More text.</p>")

        self.assertIn("NIH: funds research.", text)

    def test_entities_and_spacing_are_cleaned(self) -> None:
        text = summary_to_text("<p>Fish &amp; chips   and\n  rice &lt; 5</p>")

        self.assertEqual("Fish & chips and rice < 5", text)

    def test_empty_summary_gives_empty_text(self) -> None:
        self.assertEqual("", summary_to_text(""))
        self.assertEqual("", summary_to_text('<p class="">NIH: Institute</p>'))


class SplitTests(unittest.TestCase):
    def test_short_text_is_one_part(self) -> None:
        self.assertEqual(["Hello world."], split_into_parts("Hello world.", limit=100))

    def test_nothing_gives_no_parts(self) -> None:
        self.assertEqual([], split_into_parts("", limit=100))

    def test_paragraphs_are_packed_and_no_part_is_over_the_limit(self) -> None:
        paragraphs = [f"Paragraph {i} " + " ".join(["word"] * 20) for i in range(12)]
        parts = split_into_parts("\n\n".join(paragraphs), limit=300)

        self.assertGreater(len(parts), 1)
        self.assertTrue(all(len(part) <= 300 for part in parts))
        self.assertEqual("\n\n".join(parts), "\n\n".join(paragraphs))  # nothing lost, nothing reordered

    def test_a_single_huge_paragraph_is_split_on_sentence_ends(self) -> None:
        paragraph = " ".join(f"Sentence number {i} is here." for i in range(60))
        parts = split_into_parts(paragraph, limit=200)

        self.assertTrue(all(len(part) <= 200 for part in parts))
        self.assertTrue(all(part.endswith(".") for part in parts))
        self.assertEqual(paragraph.split(), " ".join(parts).split())


class ParseTests(unittest.TestCase):
    def test_only_english_topics_are_read(self) -> None:
        data = _xml(
            _topic_xml("1", "Stress", STRESS_HTML),
            _topic_xml("2", "Estrés", "<p>Texto.</p>", language="Spanish"),
        )

        topics = parse_topics(data)

        self.assertEqual(["Stress"], [t.title for t in topics])
        self.assertEqual("1", topics[0].topic_id)
        self.assertEqual("https://medlineplus.gov/t1.html", topics[0].url)
        self.assertEqual(("Skin, Hair and Nails",), topics[0].groups)
        self.assertIn("<p>Stress is how your", topics[0].summary_html)

    def test_a_file_on_disk_is_read(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / FILE
            path.write_bytes(_xml(_topic_xml("1", "Stress", STRESS_HTML)))

            self.assertEqual(1, len(parse_topics(path)))

    def test_find_matches_titles_ignoring_case(self) -> None:
        topics = [Topic("1", "Hair Loss", "u", ""), Topic("2", "Acne", "u", ""), Topic("3", "Hair Problems", "u", "")]

        self.assertEqual(["1", "3"], [t.topic_id for t in find_topics(topics, "HAIR")])
        self.assertEqual([], find_topics(topics, "  "))


class BuildTests(unittest.TestCase):
    def setUp(self) -> None:
        self.topics = parse_topics(
            _xml(
                _topic_xml("1", "Stress", STRESS_HTML),
                _topic_xml("2", "Diabetes", "<p>If you have diabetes, check with your provider.</p>"),
                _topic_xml("3", "Acne", "<p>Acne is a skin condition.</p>"),
            )
        )

    def build(self, preset: list[PresetTopic], **kwargs):
        return build_rows(self.topics, preset, source_file=FILE, fetched="2026-10-24", **kwargs)

    def test_a_row_carries_the_source_and_licence_and_never_a_review_status(self) -> None:
        result = self.build(_preset(("1", "Stress", "Mental health")))

        row = result.rows[0]
        self.assertEqual("medlineplus.1", row["knowledge_id"])
        self.assertEqual("Mental health", row["condition"])
        self.assertEqual("condition_basic", row["category"])
        self.assertEqual("Stress", row["title"])
        self.assertEqual(medlineplus.SOURCE_NAME, row["source_name"])
        self.assertEqual("https://medlineplus.gov/t1.html", row["source_url"])
        self.assertIn("Public domain", row["source_license_notes"])
        self.assertIn("excludes A.D.A.M. and ASHP", row["source_license_notes"])
        self.assertIn(FILE, row["source_license_notes"])
        self.assertNotIn("review_status", row)
        self.assertNotIn("source_published_at_utc", row)  # MedlinePlus gives a creation date, not an update date

    def test_a_topic_that_breaks_the_content_rules_is_left_out_whole_and_explained(self) -> None:
        result = self.build(_preset(("1", "Stress", "Mental health"), ("2", "Diabetes", "Diabetes")))

        self.assertEqual(["medlineplus.1"], [r["knowledge_id"] for r in result.rows])
        self.assertEqual(1, result.imported_topics)
        rejected = result.rejected[0]
        self.assertEqual("2", rejected["topicId"])
        self.assertEqual(["prohibited_medical_advice"], rejected["errors"])
        self.assertIn("If you have diabetes", rejected["matches"][0]["context"])

    def test_the_text_is_never_reworded_to_pass(self) -> None:
        result = self.build(_preset(("2", "Diabetes", "Diabetes")))

        self.assertEqual([], result.rows)  # left out, not edited

    def test_a_long_topic_becomes_parts_with_stable_ids_and_titles(self) -> None:
        long_html = "".join(f"<p>Paragraph {i} " + "word " * 80 + "</p>" for i in range(30))
        topics = parse_topics(_xml(_topic_xml("9", "Sleep", long_html)))

        result = build_rows(topics, _preset(("9", "Sleep", "Mental health")), source_file=FILE, fetched="2026-10-24")

        self.assertGreater(len(result.rows), 1)
        self.assertEqual("medlineplus.9", result.rows[0]["knowledge_id"])
        self.assertEqual("medlineplus.9.p2", result.rows[1]["knowledge_id"])
        self.assertEqual(f"Sleep (part 1 of {len(result.rows)})", result.rows[0]["title"])
        self.assertTrue(all(len(r["chunk_text"]) <= medlineplus.PART_LIMIT for r in result.rows))
        self.assertEqual(1, result.imported_topics)

    def test_if_one_part_of_a_long_topic_is_rejected_none_of_it_is_imported(self) -> None:
        paragraphs = [f"<p>Paragraph {i} " + "word " * 80 + "</p>" for i in range(30)]
        paragraphs[25] = "<p>Take a higher dose of your medicine.</p>"
        topics = parse_topics(_xml(_topic_xml("9", "Sleep", "".join(paragraphs))))

        result = build_rows(topics, _preset(("9", "Sleep", "Mental health")), source_file=FILE, fetched="2026-10-24")

        self.assertEqual([], result.rows)
        self.assertEqual(0, result.imported_topics)
        self.assertEqual("9", result.rejected[0]["topicId"])

    def test_an_empty_summary_is_rejected(self) -> None:
        topics = parse_topics(_xml(_topic_xml("5", "Blank", "")))

        result = build_rows(topics, _preset(("5", "Blank", "x")), source_file=FILE, fetched="d")

        self.assertEqual(["empty_summary"], result.rejected[0]["errors"])

    def test_missing_and_renamed_topics_are_reported(self) -> None:
        result = self.build(_preset(("3", "Skin spots", "Skin and acne"), ("404", "Gone", "x")))

        self.assertEqual(["medlineplus.3"], [r["knowledge_id"] for r in result.rows])  # a rename is a warning only
        self.assertEqual(["3: 'Skin spots' is now 'Acne'"], result.renamed)
        self.assertEqual(["404 (Gone)"], result.not_found)

    def test_rows_follow_the_topic_list_order_and_building_twice_gives_the_same_rows(self) -> None:
        preset = _preset(("3", "Acne", "Skin and acne"), ("1", "Stress", "Mental health"))

        first = self.build(preset)
        second = self.build(preset)

        self.assertEqual(["medlineplus.3", "medlineplus.1"], [r["knowledge_id"] for r in first.rows])
        self.assertEqual(first.rows, second.rows)

    def test_the_file_written_passes_the_existing_importer_cleanly(self) -> None:
        result = self.build(_preset(("1", "Stress", "Mental health"), ("2", "Diabetes", "Diabetes"), ("3", "Acne", "Skin")))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "drafts.json"
            medlineplus.write_rows(path, result.rows)

            report = importer.validate_file(path)

        self.assertTrue(report.ok, [(r.knowledge_id, r.errors) for r in report.rows])
        self.assertEqual(2, len(report.items))
        self.assertTrue(all(item["knowledgeId"].startswith("medlineplus.") for item in report.items))

    def test_explain_prohibited_shows_the_phrase_in_context(self) -> None:
        found = explain_prohibited("Blood tests", "The result is given in mg/dL (milligrams per deciliter) for adults.")

        self.assertEqual(1, len(found))
        self.assertIn("mg/dL", found[0]["context"])
        self.assertEqual([], explain_prohibited("Acne", "Acne is a skin condition."))


class PresetTests(unittest.TestCase):
    def _write(self, data) -> Path:
        folder = tempfile.mkdtemp()
        path = Path(folder) / "topics.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        return path

    def test_a_list_or_an_object_with_topics_loads(self) -> None:
        entry = {"id": 4, "title": "Diabetes", "condition": "Diabetes", "community": "diabetes"}

        self.assertEqual("4", load_preset(self._write([entry]))[0].topic_id)
        self.assertEqual("Diabetes", load_preset(self._write({"_note": "x", "topics": [entry]}))[0].condition)

    def test_bad_lists_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            load_preset(self._write([{"id": "1"}]))  # no condition
        with self.assertRaises(ValueError):
            load_preset(self._write([{"id": "1", "condition": "a"}, {"id": "1", "condition": "b"}]))
        with self.assertRaises(ValueError):
            load_preset(self._write({"topics": "nope"}))

    def test_the_bundled_topic_list_is_well_formed(self) -> None:
        preset = load_preset(SCRIPTS / "medlineplus_topics.json")

        self.assertGreater(len(preset), 20)
        self.assertTrue(all(t.topic_id.isdigit() and t.condition for t in preset))
        self.assertTrue(all(t.community in KNOWN_COMMUNITY_SLUGS for t in preset), "an unknown community slug")
        ids = {t.topic_id for t in preset}
        self.assertTrue(
            ids.isdisjoint({"424", "6091", "4935", "4146", "6811"}),
            "suicide, self-harm and medicine topics are deliberately not in the list",
        )


class FetchTests(unittest.TestCase):
    INDEX = (
        '<a href="/xml/mplus_topics_2026-10-22.xml">a</a><a href="/xml/mplus_topics_2026-10-24.xml">b</a>'
        '<a href="/xml/mplus_topics_compressed_2026-10-25.zip">z</a><a href="/xml/mplus_topics_2012-06-01.dtd">d</a>'
        '<a href="/xml/mplus_topics_2026-10-23.xml">c</a>'
    )

    def test_the_newest_dated_xml_file_is_chosen(self) -> None:
        self.assertEqual("2026-10-24", latest_file_date(self.INDEX))

    def test_a_page_with_no_file_is_an_error(self) -> None:
        with self.assertRaises(RuntimeError):
            latest_file_date("<html>nothing</html>")

    def _client(self, requests: list[httpx.Request], *, status: int = 200) -> httpx.Client:
        data = _xml(_topic_xml("1", "Stress", STRESS_HTML))

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.url.path.endswith("xml.html"):
                return httpx.Response(200, text=self.INDEX)
            return httpx.Response(status, content=data)

        return httpx.Client(transport=httpx.MockTransport(handler), headers={"User-Agent": "test"})

    def test_the_file_is_downloaded_once_then_taken_from_the_cache(self) -> None:
        requests: list[httpx.Request] = []
        with tempfile.TemporaryDirectory() as folder:
            first, date = medlineplus.fetch_topics_file(folder, client=self._client(requests))
            downloads_after_first = [r for r in requests if r.url.path.endswith(".xml")]
            second, _ = medlineplus.fetch_topics_file(folder, client=self._client(requests))
            downloads_after_second = [r for r in requests if r.url.path.endswith(".xml")]

            self.assertEqual("2026-10-24", date)
            self.assertEqual(FILE, first.name)
            self.assertEqual(first, second)
            self.assertEqual(1, len(downloads_after_first))
            self.assertEqual(1, len(downloads_after_second))  # the second call did not download again
            self.assertEqual(1, len(parse_topics(first)))
            self.assertEqual([], list(Path(folder).glob("*.part")))

    def test_a_failed_download_leaves_no_file_that_looks_complete(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(httpx.HTTPStatusError):
                medlineplus.fetch_topics_file(folder, client=self._client([], status=503))

            self.assertFalse((Path(folder) / FILE).exists())


class CommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(SCRIPTS))
        import medlineplus_import

        cls.cli = medlineplus_import

    def setUp(self) -> None:
        self.folder = Path(tempfile.mkdtemp())
        self.xml = self.folder / FILE
        self.xml.write_bytes(
            _xml(_topic_xml("1", "Stress", STRESS_HTML), _topic_xml("2", "Diabetes", "<p>If you have diabetes...</p>"))
        )
        self.preset = self.folder / "topics.json"
        self.preset.write_text(
            json.dumps(
                {
                    "topics": [
                        {"id": "1", "title": "Stress", "condition": "Mental health"},
                        {"id": "2", "title": "Diabetes", "condition": "Diabetes"},
                    ]
                }
            ),
            encoding="utf-8",
        )

    def test_build_writes_the_importable_rows_and_the_rejects(self) -> None:
        out, rejects = self.folder / "drafts.json", self.folder / "rejects.json"

        code = self.cli.main(
            ["--xml", str(self.xml), "build", "--preset", str(self.preset), "--output", str(out), "--rejects", str(rejects)]
        )

        self.assertEqual(0, code)
        self.assertEqual(["medlineplus.1"], [r["knowledge_id"] for r in json.loads(out.read_text(encoding="utf-8"))])
        self.assertEqual("2", json.loads(rejects.read_text(encoding="utf-8"))[0]["topicId"])
        self.assertTrue(importer.validate_file(out).ok)

    def test_build_fails_when_nothing_could_be_imported(self) -> None:
        only_rejected = self.folder / "only.json"
        only_rejected.write_text(json.dumps([{"id": "2", "title": "Diabetes", "condition": "Diabetes"}]), encoding="utf-8")

        code = self.cli.main(
            ["--xml", str(self.xml), "build", "--preset", str(only_rejected), "--output", str(self.folder / "o.json")]
        )

        self.assertEqual(2, code)

    def test_a_bad_topic_list_is_reported_not_a_traceback(self) -> None:
        bad = self.folder / "bad.json"
        bad.write_text(json.dumps([{"id": "1"}]), encoding="utf-8")

        code = self.cli.main(["--xml", str(self.xml), "build", "--preset", str(bad), "--output", str(self.folder / "o.json")])

        self.assertEqual(2, code)

    def test_find_lists_matching_titles(self) -> None:
        self.assertEqual(0, self.cli.main(["--xml", str(self.xml), "find", "stress"]))


if __name__ == "__main__":
    unittest.main()
