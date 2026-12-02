"""Tests for bilingual EN / FR-CA language detection."""

from __future__ import annotations

import pytest

from core.lang_detect import _EN_WORDS, _FR_WORDS, detect_language


def test_word_lists_are_strictly_disjoint() -> None:
    assert _FR_WORDS.isdisjoint(_EN_WORDS)


@pytest.mark.parametrize(
    "text",
    [
        "Good morning, please read this English paragraph aloud right now.",
        "The quick brown fox jumps over the lazy dog near the river.",
        "Open the desktop overlay and read my clipboard text clearly.",
    ],
)
def test_english_sentences_detected_as_en_ca(text: str) -> None:
    assert detect_language(text) == "en-CA"


@pytest.mark.parametrize(
    "text",
    [
        "Bonjour tout le monde, j'espère que vous passez une excellente journée à Montréal.",
        "Il fait vraiment froid aujourd'hui au Québec, alors prends ton manteau d'hiver.",
        "Merci beaucoup pour votre aide, je vais écouter ce message immédiatement.",
    ],
)
def test_french_sentences_detected_as_fr_ca(text: str) -> None:
    assert detect_language(text) == "fr-CA"


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("Café chaud", "fr-CA"),
        ("Ça va?", "fr-CA"),
        ("Très bien", "fr-CA"),
        ("Allô toi", "fr-CA"),
        ("Bonjour merci", "fr-CA"),
        ("C'est beau", "fr-CA"),
        ("Hello world", "en-CA"),
        ("Thank you", "en-CA"),
        ("Good morning", "en-CA"),
    ],
)
def test_short_phrases_under_four_words(phrase: str, expected: str) -> None:
    assert detect_language(phrase) == expected


@pytest.mark.parametrize("text", ["", "   \n\t ", "12345", "... --- !!!"])
def test_empty_or_non_lexical_input_falls_back_gracefully(text: str) -> None:
    assert detect_language(text) == "en-CA"
    assert detect_language(text, default="fr-CA") == "fr-CA"
