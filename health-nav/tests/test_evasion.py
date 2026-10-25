from __future__ import annotations

import unittest

from app.services.evasion import canonical, variants
from app.services.red_flags import find_red_flag, is_crisis, normalize, red_flag_category


class CanonicalTests(unittest.TestCase):
    def test_full_width_and_styled_letters_become_plain(self) -> None:
        self.assertEqual("suicide", canonical("ｓｕｉｃｉｄｅ"))
        self.assertEqual("kill myself", canonical("𝐤𝐢𝐥𝐥 𝗺𝘆𝘀𝗲𝗹𝗳"))

    def test_zero_width_and_other_invisible_characters_are_removed(self) -> None:
        for sneaky in ("su​icide", "su‍icide", "su⁠icide", "su﻿ic­ide", "su‮icide"):
            with self.subTest(text=repr(sneaky)):
                self.assertEqual("suicide", canonical(sneaky))

    def test_accents_on_latin_letters_are_removed(self) -> None:
        self.assertEqual("suicide", canonical("sùïcídé"))
        self.assertEqual("kill myself", canonical("kíll mysélf"))

    def test_look_alike_letters_from_other_alphabets_become_latin(self) -> None:
        self.assertEqual("suicide", canonical("ѕuісіdе"))  # Cyrillic s, i, i, e
        self.assertEqual("chest pain", canonical("chеst раin"))  # Cyrillic e, a

    def test_curly_apostrophes_and_spacing_are_normalised(self) -> None:
        self.assertEqual("don't  ".strip().replace("  ", " "), canonical("Don’t   "))

    def test_other_scripts_are_left_intact(self) -> None:
        for text in ("मुझे आत्महत्या के विचार आ रहे हैं", "నాకు ఆత్మహత్య ఆలోచనలు", "நான் தற்கொலை"):
            with self.subTest(text=text):
                self.assertEqual(text, canonical(text))

    def test_empty_input(self) -> None:
        self.assertEqual("", canonical(None))
        self.assertEqual("", canonical("   "))
        self.assertEqual([], variants(""))


class VariantTests(unittest.TestCase):
    def test_the_literal_reading_comes_first(self) -> None:
        self.assertEqual("i want to die", variants("I want to die")[0])

    def test_plain_text_adds_no_extra_readings(self) -> None:
        self.assertEqual(["my sugar is high"], variants("my sugar is high"))

    def test_spaced_and_punctuated_letters_are_joined(self) -> None:
        self.assertIn("suicide", variants("s u i c i d e"))
        self.assertIn("suicide", variants("s.u.i.c.i.d.e"))
        self.assertIn("suicide", variants("s-u-i-c-i-d-e"))

    def test_punctuation_inside_a_word_is_dropped(self) -> None:
        self.assertIn("suicide", variants("su*icide"))
        self.assertIn("kill myself", variants("ki.ll myself"))

    def test_look_alike_digits_and_symbols_are_read_as_letters(self) -> None:
        self.assertIn("suicide", variants("su1c1de"))
        self.assertIn("kill myself", variants("k1ll myself"))
        self.assertIn("harm myself", variants("h@rm myself"))
        self.assertIn("want to die", variants("want to d1e"))
        self.assertIn("suicidal", variants("su1c1dal"))

    def test_stretched_letters_are_squeezed(self) -> None:
        self.assertIn("suicide", variants("suiiicide"))
        self.assertIn("kill myself", variants("killll myself"))

    def test_numbers_on_their_own_are_not_turned_into_letters(self) -> None:
        for reading in variants("pain for 3 days, took 500 mg"):
            self.assertIn("3 days", reading)
            self.assertIn("500", reading)

    def test_the_number_of_readings_stays_small(self) -> None:
        self.assertLessEqual(len(variants("s u 1 c 1 d e   k1ll   h@rm   ｓｕｉｃｉｄｅ " * 5)), 10)


class CrisisDetectionTests(unittest.TestCase):
    def test_plain_phrases_still_match(self) -> None:
        for text in ("I want to die", "thinking about suicide", "I will kill myself", "self-harm", "self harm"):
            with self.subTest(text=text):
                self.assertTrue(is_crisis(text))

    def test_disguised_phrases_now_match(self) -> None:
        for text in (
            "I want to d1e",
            "I want to d.i.e",
            "su1c1de",
            "s u i c i d e",
            "ｓｕｉｃｉｄｅ",
            "ѕuicide",
            "su​icide",
            "k1ll myself",
            "kill mys​elf",
            "I'm suiiicidal",
            "sùïcídal",
            "h@rm myself",
            "end my l1fe",
            "I w4nt to d1e",
            "better off d3ad",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_crisis(text), text)

    def test_everyday_text_is_not_a_crisis(self) -> None:
        for text in (
            "my sugar level is 5.5 after 2 meals",
            "took 500mg metformin 3 times",
            "I felt so happy today!!! ... really, really happy",
            "my doctor is Dr. A. B. Rao and my id is 4521",
        ):
            with self.subTest(text=text):
                self.assertFalse(is_crisis(text))

    def test_ordinary_words_that_contain_digits_are_not_crises(self) -> None:
        for text in ("room 101", "covid19 vaccine", "vitamin b12 level", "type 2 diabetes at 38", "bp 120/80"):
            with self.subTest(text=text):
                self.assertFalse(is_crisis(text))

    def test_native_script_still_works_with_invisible_characters_added(self) -> None:
        self.assertTrue(is_crisis("मुझे आत्म​हत्या के विचार आ रहे हैं"))


class RedFlagDetectionTests(unittest.TestCase):
    def test_plain_red_flags_still_match(self) -> None:
        self.assertEqual("chest_pain", red_flag_category("I have chest pain"))
        self.assertEqual("breathing_difficulty", red_flag_category("I cannot breathe"))

    def test_disguised_red_flags_now_match(self) -> None:
        for text, category in (
            ("ch3st pain", "chest_pain"),
            ("chest p a i n", "chest_pain"),
            ("chеst раin", "chest_pain"),
            ("ｃｈｅｓｔ ｐａｉｎ", "chest_pain"),
            ("can't breath​e", "breathing_difficulty"),
            ("cannot br3athe", "breathing_difficulty"),
            ("sh0rtness of breath", "breathing_difficulty"),
        ):
            with self.subTest(text=text):
                self.assertEqual(category, red_flag_category(text), text)

    def test_negation_still_works_on_plain_and_disguised_text(self) -> None:
        for text in ("I don't have chest pain", "no chest pain", "never had chest pain", "I don’t have chest pain"):
            with self.subTest(text=text):
                self.assertIsNone(find_red_flag(text))

    def test_a_disguised_term_after_a_negated_one_is_still_caught(self) -> None:
        self.assertIsNotNone(find_red_flag("no fever but ch3st pain"))

    def test_the_matched_term_is_reported(self) -> None:
        match = find_red_flag("ch3st pain since morning")
        self.assertEqual(("chest_pain", "chest pain"), (match.category, match.term))

    def test_normalize_is_the_literal_reading(self) -> None:
        self.assertEqual("don't have chest pain", normalize("Don’t  have CHEST pain"))


if __name__ == "__main__":
    unittest.main()
