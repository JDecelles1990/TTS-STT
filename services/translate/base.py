"""Pure-Python TranslatorProvider interface and offline mock."""

from __future__ import annotations

from abc import ABC, abstractmethod


class TranslatorProvider(ABC):
    """Abstract base class for EN <-> FR text translation."""

    @property
    def provider_name(self) -> str:
        """Canonical provider identifier used for history logging."""
        return "unknown"

    @abstractmethod
    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate text from source_lang ('en-CA'/'en') to target_lang ('fr-CA'/'fr')."""


class MockTranslatorProvider(TranslatorProvider):
    """Deterministic TranslatorProvider double for headless offline tests."""

    def __init__(
        self,
        translations: dict[tuple[str, str], str] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.translations = translations or {}
        self.error = error
        self.calls: list[tuple[str, str, str]] = []

    @property
    def provider_name(self) -> str:
        return "mock"

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        self.calls.append((text, source_lang, target_lang))
        if self.error is not None:
            raise self.error
        key = (text, target_lang)
        if key in self.translations:
            return self.translations[key]
        short = "FR" if target_lang.lower().startswith("fr") else "EN"
        return f"[{short}] {text}"
