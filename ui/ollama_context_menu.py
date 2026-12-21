"""Non-blocking right-click Ollama context menu controller and QThread worker."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtCore import QBuffer, QIODevice, QObject, QPoint, QThread, Qt, Signal
from PySide6.QtGui import QAction, QGuiApplication, QImage, QTextCursor
from PySide6.QtWidgets import QMenu, QWidget

from core.models import OverlayState
from core.overlay_state import OverlayController
from services.ollama_actions import (
    NO_SELECTION_ACTIONS,
    SELECTION_ACTIONS,
    OllamaActionClient,
    OllamaActionSpec,
    OllamaClientError,
    normalize_qt_text,
)
from ui.ollama_preview_dialog import OllamaPreviewDialog

if TYPE_CHECKING:
    from ui.reading_editor import ReadingEditor


@dataclass(frozen=True, slots=True)
class EditorActionSnapshot:
    """Immutable editor snapshot captured before dispatching an Ollama worker."""

    request_id: int
    action: OllamaActionSpec
    had_selection: bool
    sel_start: int
    sel_end: int
    original_text: str
    full_doc_text: str
    cursor_pos: int


def qimage_to_png_base64(image: QImage) -> str:
    """Encode a non-null QImage into a base64 PNG string for Ollama multimodal /api/chat."""
    if image is None or image.isNull():
        raise OllamaClientError("Clipboard has no valid image")

    ba = QBuffer()
    if not ba.open(QIODevice.OpenModeFlag.WriteOnly):
        raise OllamaClientError("Failed to open image buffer")
    try:
        if not image.save(ba, "PNG"):
            raise OllamaClientError("Failed to encode clipboard image as PNG")
        raw_bytes = bytes(ba.data())
    finally:
        ba.close()

    if not raw_bytes:
        raise OllamaClientError("Encoded clipboard image is empty")
    return base64.b64encode(raw_bytes).decode("ascii")


class OllamaActionWorker(QThread):
    """Background QThread running a single OllamaActionClient.run_action() call."""

    completed = Signal(object, str)
    failed = Signal(object, str)

    def __init__(
        self,
        client: OllamaActionClient,
        snapshot: EditorActionSnapshot,
        user_text: str,
        *,
        images_b64: list[str] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._client = client
        self._snapshot = snapshot
        self._user_text = user_text
        self._images_b64 = list(images_b64) if images_b64 else None

    def run(self) -> None:
        try:
            output = self._client.run_action(
                self._snapshot.action,
                self._user_text,
                images_b64=self._images_b64,
            )
        except OllamaClientError as exc:
            self.failed.emit(self._snapshot, str(exc) or "Ollama offline")
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(self._snapshot, str(exc) or "Ollama offline")
        else:
            self.completed.emit(self._snapshot, output)


class OllamaContextMenuController(QObject):
    """Manages ReadingEditor right-click Ollama actions with snapshot safety and Undo blocks."""

    def __init__(
        self,
        editor: ReadingEditor,
        overlay: QWidget,
        controller: OverlayController,
        *,
        client: OllamaActionClient | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent or overlay)
        self._editor = editor
        self._overlay = overlay
        self._controller = controller
        self._client = client or OllamaActionClient()
        self._request_id = 0
        self._active_workers: set[OllamaActionWorker] = set()
        self._active_menu: QMenu | None = None
        self._active_dialog: OllamaPreviewDialog | None = None
        self._running_notice_active = False

        self._editor.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._editor.customContextMenuRequested.connect(self.show_context_menu)

    @property
    def client(self) -> OllamaActionClient:
        return self._client

    @property
    def active_dialog(self) -> OllamaPreviewDialog | None:
        return self._active_dialog

    @property
    def active_menu(self) -> QMenu | None:
        return self._active_menu

    @property
    def current_request_id(self) -> int:
        return self._request_id

    def build_context_menu(self, pos: QPoint | None = None) -> QMenu:
        """Build standard context menu extended with selection/no-selection Ollama actions."""
        _ = pos
        menu = self._editor.createStandardContextMenu()
        menu.setParent(self._overlay)
        menu.addSeparator()

        header = menu.addAction(f"Ollama ({self._client.model})")
        header.setEnabled(False)

        cursor = self._editor.textCursor()
        selected_clean = normalize_qt_text(cursor.selectedText()) if cursor.hasSelection() else ""
        has_selection = bool(cursor.hasSelection() and selected_clean.strip())

        if has_selection:
            for spec in SELECTION_ACTIONS:
                act = QAction(spec.label, menu)
                act.setData(spec.action_id)
                act.triggered.connect(
                    lambda _chk=False, s=spec: self.trigger_action(s)
                )
                menu.addAction(act)
        else:
            has_doc_text = bool(self._editor.toPlainText().strip())
            clipboard = QGuiApplication.clipboard()
            clip_text = clipboard.text() if clipboard is not None else ""
            has_clip_text = bool(clip_text and clip_text.strip())
            clip_image = clipboard.image() if clipboard is not None else QImage()
            has_clip_image = clip_image is not None and not clip_image.isNull()

            for spec in NO_SELECTION_ACTIONS:
                if spec.scope == "clipboard_text" and not has_clip_text:
                    continue
                if spec.scope == "clipboard_image" and not has_clip_image:
                    continue

                act = QAction(spec.label, menu)
                act.setData(spec.action_id)
                if spec.scope == "document":
                    act.setEnabled(has_doc_text)
                act.triggered.connect(
                    lambda _chk=False, s=spec: self.trigger_action(s)
                )
                menu.addAction(act)

        return menu

    def show_context_menu(self, pos: QPoint) -> QMenu:
        """Display the extended context menu non-blockingly at viewport coordinates."""
        menu = self.build_context_menu(pos)
        self._active_menu = menu
        global_pos = self._editor.viewport().mapToGlobal(pos)
        menu.popup(global_pos)
        return menu

    def trigger_action(self, spec: OllamaActionSpec) -> int | None:
        """Snapshot editor state, validate inputs, and run the Ollama action off-thread."""
        cursor = self._editor.textCursor()
        full_doc_text = normalize_qt_text(self._editor.toPlainText())
        raw_selected = normalize_qt_text(cursor.selectedText()) if cursor.hasSelection() else ""
        had_selection = bool(cursor.hasSelection() and raw_selected.strip())
        sel_start = cursor.selectionStart() if had_selection else 0
        sel_end = cursor.selectionEnd() if had_selection else 0
        cursor_pos = cursor.position()

        images_b64: list[str] | None = None
        if spec.scope == "selection":
            if not had_selection:
                return None
            user_text = raw_selected
        elif spec.scope == "document":
            if not full_doc_text.strip():
                return None
            user_text = full_doc_text
        elif spec.scope == "clipboard_text":
            clipboard = QGuiApplication.clipboard()
            clip_text = normalize_qt_text(clipboard.text() if clipboard is not None else "")
            if not clip_text.strip():
                self._controller.set_status_notice("Ollama: clipboard has no text")
                return None
            user_text = clip_text
        elif spec.scope == "clipboard_image":
            clipboard = QGuiApplication.clipboard()
            clip_img = clipboard.image() if clipboard is not None else QImage()
            try:
                images_b64 = [qimage_to_png_base64(clip_img)]
            except OllamaClientError as exc:
                self._controller.set_status_notice(f"Ollama: {exc}")
                return None
            user_text = "Read and explain the attached clipboard screenshot."
        else:
            return None

        self._request_id += 1
        req_id = self._request_id
        snapshot = EditorActionSnapshot(
            request_id=req_id,
            action=spec,
            had_selection=had_selection,
            sel_start=sel_start,
            sel_end=sel_end,
            original_text=user_text if spec.scope == "selection" else full_doc_text,
            full_doc_text=full_doc_text,
            cursor_pos=cursor_pos,
        )

        self._running_notice_active = True
        self._controller.set_status_notice(f"Ollama: running '{spec.label}'…")

        worker = OllamaActionWorker(
            self._client,
            snapshot,
            user_text,
            images_b64=images_b64,
            parent=self,
        )
        self._active_workers.add(worker)
        worker.completed.connect(
            self._on_worker_completed,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.failed.connect(
            self._on_worker_failed,
            Qt.ConnectionType.QueuedConnection,
        )
        worker.finished.connect(
            lambda w=worker: self._cleanup_worker(w),
            Qt.ConnectionType.QueuedConnection,
        )
        worker.start()
        return req_id

    def cancel_pending(self, *, wait_ms: int = 0) -> None:
        """Invalidate in-flight Ollama completions, close active preview, and join workers."""
        self._request_id += 1
        if self._running_notice_active:
            self._running_notice_active = False
            current_notice = self._controller.snapshot().status_notice
            if current_notice.startswith("Ollama: running "):
                self._controller.set_status_notice("")

        if self._active_menu is not None:
            self._active_menu.close()
            self._active_menu.deleteLater()
            self._active_menu = None

        if self._active_dialog is not None:
            self._active_dialog.close()
            self._active_dialog.deleteLater()
            self._active_dialog = None

        if wait_ms > 0:
            for worker in list(self._active_workers):
                if worker.isRunning():
                    worker.wait(wait_ms)

    def _cleanup_worker(self, worker: OllamaActionWorker) -> None:
        self._active_workers.discard(worker)
        worker.deleteLater()

    def _is_target_fresh(self, snapshot: EditorActionSnapshot) -> bool:
        """Verify editor text/selection still matches snapshot and STT is not streaming."""
        ctrl_snap = self._controller.snapshot()
        if ctrl_snap.state == OverlayState.STT_LISTENING:
            return False

        cur_full = normalize_qt_text(self._editor.toPlainText())
        if cur_full != snapshot.full_doc_text:
            return False

        if snapshot.action.scope == "selection":
            if not snapshot.had_selection:
                return False
            if snapshot.sel_end > len(cur_full):
                return False
            return cur_full[snapshot.sel_start : snapshot.sel_end] == snapshot.original_text

        if snapshot.action.scope == "clipboard_text":
            return 0 <= snapshot.cursor_pos <= len(cur_full)

        return True

    def _apply_in_place(self, snapshot: EditorActionSnapshot, output: str) -> None:
        """Mutate ReadingEditor inside a single beginEditBlock/endEditBlock for 1-step Undo."""
        cursor = QTextCursor(self._editor.document())
        cursor.beginEditBlock()
        try:
            mode = snapshot.action.mode
            scope = snapshot.action.scope
            if mode == "replace" and scope == "selection":
                cursor.setPosition(snapshot.sel_start)
                cursor.setPosition(snapshot.sel_end, QTextCursor.MoveMode.KeepAnchor)
                cursor.insertText(output)
            elif mode == "replace" and scope == "document":
                cursor.select(QTextCursor.SelectionType.Document)
                cursor.insertText(output)
            elif mode == "insert_below":
                cursor.setPosition(snapshot.sel_end)
                cur_full = normalize_qt_text(self._editor.toPlainText())
                prefix = "\n" if snapshot.sel_end > 0 and cur_full[snapshot.sel_end - 1] == "\n" else "\n\n"
                cursor.insertText(f"{prefix}{output}")
            elif mode == "insert_at_cursor":
                cursor.setPosition(snapshot.cursor_pos)
                cursor.insertText(output)
        finally:
            cursor.endEditBlock()
        self._editor.setTextCursor(cursor)

    def _open_preview_dialog(
        self,
        snapshot: EditorActionSnapshot,
        output: str,
        *,
        can_replace: bool,
        notice: str = "",
    ) -> OllamaPreviewDialog:
        if self._active_dialog is not None:
            self._active_dialog.close()
            self._active_dialog.deleteLater()
            self._active_dialog = None

        dialog = OllamaPreviewDialog(
            action_title=snapshot.action.label,
            output_text=output,
            can_replace=can_replace,
            notice=notice,
            parent=self._overlay,
        )
        dialog.replace_requested.connect(
            lambda text, snap=snapshot: self._on_preview_replace(snap, text)
        )
        dialog.insert_requested.connect(
            lambda text, snap=snapshot: self._on_preview_insert(snap, text)
        )
        dialog.speak_requested.connect(self._on_preview_speak)
        self._active_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def _on_preview_replace(self, snapshot: EditorActionSnapshot, text: str) -> None:
        cursor = QTextCursor(self._editor.document())
        cursor.beginEditBlock()
        try:
            if snapshot.had_selection and self._is_target_fresh(snapshot):
                cursor.setPosition(snapshot.sel_start)
                cursor.setPosition(snapshot.sel_end, QTextCursor.MoveMode.KeepAnchor)
                cursor.insertText(text)
            else:
                cursor.select(QTextCursor.SelectionType.Document)
                cursor.insertText(text)
        finally:
            cursor.endEditBlock()
        self._editor.setTextCursor(cursor)

    def _on_preview_insert(self, snapshot: EditorActionSnapshot, text: str) -> None:
        doc_len = len(normalize_qt_text(self._editor.toPlainText()))
        cursor = QTextCursor(self._editor.document())
        cursor.beginEditBlock()
        try:
            if snapshot.had_selection and self._is_target_fresh(snapshot):
                cursor.setPosition(snapshot.sel_end)
                cur_full = normalize_qt_text(self._editor.toPlainText())
                prefix = "\n" if snapshot.sel_end > 0 and cur_full[snapshot.sel_end - 1] == "\n" else "\n\n"
                cursor.insertText(f"{prefix}{text}")
            else:
                pos = min(max(0, self._editor.textCursor().position()), doc_len)
                cursor.setPosition(pos)
                cursor.insertText(text)
        finally:
            cursor.endEditBlock()
        self._editor.setTextCursor(cursor)

    def _on_preview_speak(self, text: str) -> None:
        if text.strip():
            self._controller.on_paste(text, force_replace=True)

    def _on_worker_completed(self, snapshot: EditorActionSnapshot, output: str) -> None:
        if snapshot.request_id != self._request_id:
            return
        self._running_notice_active = False
        self._controller.set_status_notice("")

        if snapshot.action.mode == "preview":
            can_replace = (
                snapshot.action.scope in ("selection", "document")
                and self._is_target_fresh(snapshot)
            )
            self._open_preview_dialog(snapshot, output, can_replace=can_replace)
            return

        if self._is_target_fresh(snapshot):
            self._apply_in_place(snapshot, output)
        else:
            self._open_preview_dialog(
                snapshot,
                output,
                can_replace=False,
                notice="Editor changed or dictation was active while Ollama ran. Review and apply below.",
            )

    def _on_worker_failed(self, snapshot: EditorActionSnapshot, error_msg: str) -> None:
        if snapshot.request_id != self._request_id:
            return
        self._running_notice_active = False
        clean_err = (error_msg or "Ollama offline").strip()
        notice = clean_err if clean_err.lower().startswith("ollama") else f"Ollama: {clean_err}"
        if len(notice) > 48:
            notice = "Ollama offline"
        self._controller.set_status_notice(notice)
