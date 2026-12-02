"""Background worker runner for non-blocking translation in Qt."""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal

from services.translate.base import TranslatorProvider


class TranslationRunner(QObject):
    """Executes TranslatorProvider.translate on a background thread with generation guard."""

    finished = Signal(int, str, str)
    failed = Signal(int, str)

    def __init__(
        self,
        translator: TranslatorProvider,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._translator = translator
        self._lock = threading.Lock()
        self._generation = 0

    @property
    def current_generation(self) -> int:
        with self._lock:
            return self._generation

    def cancel(self) -> int:
        """Invalidate any in-flight translation worker."""
        with self._lock:
            self._generation += 1
            return self._generation

    def start(self, text: str, source_lang: str, target_lang: str) -> int:
        """Start translating on a daemon thread and return the generation token."""
        with self._lock:
            self._generation += 1
            gen = self._generation

        def run() -> None:
            try:
                translated = self._translator.translate(text, source_lang, target_lang)
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    if gen != self._generation:
                        return
                self.failed.emit(gen, str(exc) or "Translation offline")
                return

            with self._lock:
                if gen != self._generation:
                    return
            self.finished.emit(gen, translated, target_lang)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return gen
