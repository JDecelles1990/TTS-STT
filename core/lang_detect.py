"""Bilingual English / Français canadien language detection."""

from __future__ import annotations

import re
import threading

from lingua import Language, LanguageDetector, LanguageDetectorBuilder

from core.models import DetectedLanguage

_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:'[A-Za-zÀ-ÖØ-öø-ÿ]+)*")
_FR_DIACRITIC_RE = re.compile(r"[àâäçéèêëîïôöùûüÿœæÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸŒÆ]")
_FR_ELISION_RE = re.compile(r"\b(?:l|d|c|j|n|s|qu|m|t)'[A-Za-zÀ-ÖØ-öø-ÿ]+", re.IGNORECASE)

# Strictly disjoint French / Québec-French and English short-phrase cue words.
_FR_WORDS: frozenset[str] = frozenset(
    {
        "allô",
        "allo",
        "au",
        "aux",
        "avec",
        "ben",
        "bien",
        "bonjour",
        "bonsoir",
        "ça",
        "ce",
        "ces",
        "cet",
        "cette",
        "chez",
        "comment",
        "courriel",
        "dans",
        "de",
        "des",
        "du",
        "elle",
        "elles",
        "en",
        "est",
        "et",
        "être",
        "fait",
        "faut",
        "il",
        "ils",
        "je",
        "la",
        "le",
        "les",
        "leur",
        "lui",
        "mais",
        "merci",
        "mon",
        "moi",
        "ne",
        "non",
        "nos",
        "notre",
        "nous",
        "oui",
        "ouais",
        "par",
        "pas",
        "pis",
        "pour",
        "pourquoi",
        "quand",
        "que",
        "quel",
        "quelle",
        "qui",
        "quoi",
        "salut",
        "se",
        "ses",
        "si",
        "son",
        "sont",
        "suis",
        "sur",
        "ta",
        "tes",
        "toi",
        "ton",
        "toujours",
        "tous",
        "tout",
        "très",
        "tu",
        "un",
        "une",
        "va",
        "vais",
        "vous",
        "votre",
    }
)

_EN_WORDS: frozenset[str] = frozenset(
    {
        "about",
        "all",
        "am",
        "an",
        "and",
        "are",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "good",
        "have",
        "hello",
        "here",
        "hey",
        "hi",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "just",
        "like",
        "me",
        "my",
        "no",
        "not",
        "now",
        "of",
        "ok",
        "okay",
        "or",
        "our",
        "please",
        "right",
        "she",
        "so",
        "some",
        "sorry",
        "thank",
        "thanks",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "today",
        "up",
        "us",
        "very",
        "was",
        "we",
        "well",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "world",
        "would",
        "yes",
        "you",
        "your",
    }
)

_detector_lock = threading.Lock()
_detector: LanguageDetector | None = None


def _get_detector() -> LanguageDetector:
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                _detector = LanguageDetectorBuilder.from_languages(
                    Language.ENGLISH,
                    Language.FRENCH,
                ).build()
    return _detector


def _heuristic_score(text: str, words: list[str]) -> tuple[int, int]:
    """Return (fr_score, en_score) for short phrases or lingua tie-breaking."""
    fr_score = len(_FR_DIACRITIC_RE.findall(text)) * 3
    fr_score += len(_FR_ELISION_RE.findall(text)) * 2
    en_score = 0

    for word in words:
        lowered = word.lower()
        if lowered in _FR_WORDS:
            fr_score += 2
        elif lowered in _EN_WORDS:
            en_score += 2

    return fr_score, en_score


def detect_language(text: str, default: DetectedLanguage = "en-CA") -> DetectedLanguage:
    """Classify text strictly as 'en-CA' or 'fr-CA'.

    Uses lingua-language-detector for phrases with 4+ lexical tokens, and a fast
    diacritic + stop-word heuristic for shorter phrases (< 4 words).
    """
    if not text or not text.strip():
        return default

    words = _WORD_RE.findall(text)
    if not words:
        return default

    if len(words) >= 4:
        detected = _get_detector().detect_language_of(text)
        if detected == Language.FRENCH:
            return "fr-CA"
        if detected == Language.ENGLISH:
            return "en-CA"

    fr_score, en_score = _heuristic_score(text, words)
    if fr_score > en_score:
        return "fr-CA"
    if en_score > fr_score:
        return "en-CA"

    detected = _get_detector().detect_language_of(text)
    if detected == Language.FRENCH:
        return "fr-CA"
    if detected == Language.ENGLISH:
        return "en-CA"
    return default
