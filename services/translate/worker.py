"""Non-blocking QThread worker runner for translation in Qt."""

from __future__ import annotations

import logging
import threading

from PySide6.QtCore import QObject, QThread, Qt, Signal

from services.translate.base import TranslatorProvider

logger = logging.getLogger(__name__)


class _TranslationThread(QThread):
    """QThread running a single TranslatorProvider.translate() call."""

    def __init__(
        self,
        generation: int,
        translator: TranslatorProvider,
        text: str,
        source_lang: str,
        target_lang: str,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.generation = generation
        self._translator = translator
        self._text = text
        self._source_lang = source_lang
        self._target_lang = target_lang
        self.result_text = ""
        self.error_msg = ""
        self.provider_name = ""
        self.status_notice = ""
        self.succeeded = False

    def run(self) -> None:
        try:
            self.result_text = self._translator.translate(
                self._text,
                self._source_lang,
                self._target_lang,
            )
            self.provider_name = str(
                getattr(
                    self._translator,
                    "last_provider_name",
                    getattr(self._translator, "provider_name", "unknown"),
                )
            )
            self.status_notice = str(
                getattr(self._translator, "last_status_notice", "")
            )
            self.succeeded = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Translation worker failed: %s", exc)
            self.error_msg = str(exc) or "Translation offline"
            self.succeeded = False


class TranslationRunner(QObject):
    """Executes TranslatorProvider.translate on a non-blocking QThread with generation guard."""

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
        self._active_threads: set[_TranslationThread] = set()
        self._provider_by_gen: dict[int, str] = {}
        self._notice_by_gen: dict[int, str] = {}

    @property
    def current_generation(self) -> int:
        with self._lock:
            return self._generation

    def pop_provider(self, generation: int, default: str = "unknown") -> str:
        """Consume and return the provider identifier for a finished generation."""
        with self._lock:
            return self._provider_by_gen.pop(generation, default)

    def pop_status_notice(self, generation: int) -> str:
        """Consume and return any optional status notice for a finished generation."""
        with self._lock:
            return self._notice_by_gen.pop(generation, "")

    def cancel(self, *, wait_ms: int = 0) -> int:
        """Invalidate in-flight translation workers and optionally wait for thread exit."""
        with self._lock:
            self._generation += 1
            gen = self._generation
            threads = list(self._active_threads)

        if wait_ms > 0:
            for worker in threads:
                if worker.isRunning():
                    worker.wait(wait_ms)
        return gen

    def start(self, text: str, source_lang: str, target_lang: str) -> int:
        """Start translating on a QThread and return the generation token."""
        with self._lock:
            self._generation += 1
            gen = self._generation

        worker = _TranslationThread(
            gen,
            self._translator,
            text,
            source_lang,
            target_lang,
            parent=self,
        )
        with self._lock:
            self._active_threads.add(worker)

        worker.finished.connect(
            lambda w=worker: self._on_thread_finished(w),
            Qt.ConnectionType.QueuedConnection,
        )
        worker.start()
        return gen

    def _on_thread_finished(self, worker: _TranslationThread) -> None:
        with self._lock:
            self._active_threads.discard(worker)
            active_gen = self._generation

        target_lang = worker._target_lang  # noqa: SLF001
        gen = worker.generation
        succeeded = worker.succeeded
        result_text = worker.result_text
        error_msg = worker.error_msg
        worker.deleteLater()

        if gen != active_gen:
            return
        if succeeded:
            with self._lock:
                self._provider_by_gen[gen] = worker.provider_name or "unknown"
                if worker.status_notice:
                    self._notice_by_gen[gen] = worker.status_notice
            self.finished.emit(gen, result_text, target_lang)
        else:
            self.failed.emit(gen, error_msg or "Translation offline")
