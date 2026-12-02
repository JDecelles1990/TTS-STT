"""Lazy-loaded faster-whisper + sounddevice streaming STT provider."""

from __future__ import annotations

import logging
import queue
import threading

import numpy as np

from services.stt.base import STTProvider

logger = logging.getLogger(__name__)


def detect_whisper_device() -> tuple[str, str]:
    """Return ('cuda', 'int8_float16') when CUDA is available, else ('cpu', 'int8')."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "int8_float16"
    except Exception:  # noqa: BLE001
        pass
    return "cpu", "int8"


class EnergyVADChunker:
    """Lightweight energy/pause VAD chunker splitting audio into speech segments."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        rms_threshold: float = 0.012,
        silence_ms: int = 600,
        max_segment_s: float = 8.0,
        min_speech_ms: int = 250,
    ) -> None:
        self.sample_rate = sample_rate
        self.rms_threshold = rms_threshold
        self._silence_samples_limit = int(sample_rate * (silence_ms / 1000.0))
        self._max_samples = int(sample_rate * max_segment_s)
        self._min_speech_samples = int(sample_rate * (min_speech_ms / 1000.0))

        self._frames: list[np.ndarray] = []
        self._total_samples = 0
        self._silence_samples = 0
        self._in_speech = False

    def reset(self) -> None:
        """Clear any buffered audio frames."""
        self._frames.clear()
        self._total_samples = 0
        self._silence_samples = 0
        self._in_speech = False

    def push(self, frame: np.ndarray) -> list[np.ndarray]:
        """Push an audio frame and return any completed speech segment(s)."""
        samples = np.asarray(frame, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return []

        rms = float(np.sqrt(np.mean(np.square(samples))))
        is_voiced = rms >= self.rms_threshold
        emitted: list[np.ndarray] = []

        if not self._in_speech:
            if not is_voiced:
                return emitted
            self._in_speech = True
            self._silence_samples = 0

        self._frames.append(samples.copy())
        self._total_samples += samples.size
        if is_voiced:
            self._silence_samples = 0
        else:
            self._silence_samples += samples.size

        if (
            self._total_samples >= self._max_samples
            or self._silence_samples >= self._silence_samples_limit
        ):
            segment = self._pop_segment()
            if segment is not None:
                emitted.append(segment)

        return emitted

    def flush(self) -> np.ndarray | None:
        """Flush buffered speech if it meets min_speech_ms, then reset."""
        return self._pop_segment()

    def _pop_segment(self) -> np.ndarray | None:
        if not self._frames:
            self.reset()
            return None
        active_samples = self._total_samples - self._silence_samples
        if active_samples < self._min_speech_samples and self._total_samples < self._max_samples:
            self.reset()
            return None
        segment = np.concatenate(self._frames).astype(np.float32, copy=False)
        self.reset()
        return segment


class FasterWhisperSTTProvider(STTProvider):
    """Streaming bilingual EN/FR dictation via faster-whisper and sounddevice."""

    def __init__(
        self,
        model_size: str = "small",
        *,
        sample_rate: int = 16000,
    ) -> None:
        super().__init__()
        self._model_size = model_size.strip() or "small"
        self._sample_rate = sample_rate

        self._lock = threading.Lock()
        self._listening = False
        self._generation = 0
        self._language: str | None = None

        self._model: object | None = None
        self._loaded_model_size: str | None = None
        self._active_device: str = "cpu"
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

    def set_model_size(self, model_size: str) -> None:
        """Update target Whisper model size (lazy-reloaded on next start())."""
        cleaned = model_size.strip() or "small"
        with self._lock:
            self._model_size = cleaned

    def set_language(self, language: str | None) -> None:
        with self._lock:
            self._language = language

    def is_listening(self) -> bool:
        with self._lock:
            return self._listening

    def start(self, language: str | None = None) -> None:
        self.stop()
        with self._lock:
            self._generation += 1
            gen = self._generation
            self._language = language
            self._listening = True
            self._stop_event = threading.Event()
            stop_event = self._stop_event

        if self._callbacks.on_started is not None:
            self._callbacks.on_started()

        worker = threading.Thread(
            target=self._listen_loop,
            args=(gen, stop_event),
            daemon=True,
        )
        with self._lock:
            self._worker = worker
        worker.start()

    def stop(self) -> None:
        with self._lock:
            was_listening = self._listening
            self._generation += 1
            self._listening = False
            self._stop_event.set()
            worker = self._worker
            self._worker = None

        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=1.0)

        if was_listening and self._callbacks.on_stopped is not None:
            self._callbacks.on_stopped()

    def _ensure_model_loaded(self, generation: int) -> object | None:
        with self._lock:
            target_size = self._model_size
            if self._model is not None and self._loaded_model_size == target_size:
                return self._model

        if self._callbacks.on_loading is not None:
            self._callbacks.on_loading(True)

        try:
            from faster_whisper import WhisperModel

            device, compute_type = detect_whisper_device()
            active_device = device
            try:
                model = WhisperModel(target_size, device=device, compute_type=compute_type)
            except Exception as cuda_exc:  # noqa: BLE001
                if device == "cuda":
                    logger.warning(
                        "CUDA WhisperModel init failed (%s); falling back to CPU int8",
                        cuda_exc,
                    )
                    active_device = "cpu"
                    model = WhisperModel(target_size, device="cpu", compute_type="int8")
                else:
                    raise

            with self._lock:
                if generation != self._generation:
                    return None
                self._model = model
                self._loaded_model_size = target_size
                self._active_device = active_device
            return model
        finally:
            if self._callbacks.on_loading is not None:
                self._callbacks.on_loading(False)

    def _listen_loop(self, generation: int, stop_event: threading.Event) -> None:
        try:
            model = self._ensure_model_loaded(generation)
            if model is None or stop_event.is_set():
                return

            import sounddevice as sd

            audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=128)
            chunker = EnergyVADChunker(sample_rate=self._sample_rate)

            def audio_callback(
                indata: np.ndarray,
                _frames: int,
                _time_info: object,
                status: object,
            ) -> None:
                if status:
                    logger.debug("sounddevice status: %s", status)
                if stop_event.is_set():
                    return
                try:
                    audio_queue.put_nowait(indata[:, 0].copy())
                except queue.Full:
                    pass

            with sd.InputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="float32",
                blocksize=int(self._sample_rate * 0.1),
                callback=audio_callback,
            ):
                while not stop_event.is_set():
                    try:
                        frame = audio_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    for segment in chunker.push(frame):
                        if stop_event.is_set():
                            break
                        self._transcribe_segment(model, segment, generation)

            if not stop_event.is_set():
                tail = chunker.flush()
                if tail is not None:
                    self._transcribe_segment(model, tail, generation)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                still_current = generation == self._generation
                if still_current:
                    self._listening = False
            if still_current:
                logger.warning("FasterWhisperSTTProvider error: %s", exc)
                if self._callbacks.on_error is not None:
                    self._callbacks.on_error(str(exc) or "Microphone STT error")

    def _reload_cpu_model(self, generation: int) -> object | None:
        from faster_whisper import WhisperModel

        with self._lock:
            if generation != self._generation:
                return None
            target_size = self._model_size

        cpu_model = WhisperModel(target_size, device="cpu", compute_type="int8")
        with self._lock:
            if generation != self._generation:
                return None
            self._model = cpu_model
            self._loaded_model_size = target_size
            self._active_device = "cpu"
        return cpu_model

    def _transcribe_segment(
        self,
        model: object,
        segment: np.ndarray,
        generation: int,
        *,
        _allow_cuda_retry: bool = True,
    ) -> None:
        with self._lock:
            if generation != self._generation or not self._listening:
                return
            language = self._language
            active_device = self._active_device

        try:
            segments_iter, info = model.transcribe(  # type: ignore[attr-defined]
                segment,
                language=language,
                vad_filter=True,
                beam_size=1,
            )
            segments = list(segments_iter)
        except Exception as exc:  # noqa: BLE001
            if _allow_cuda_retry and active_device == "cuda":
                logger.warning(
                    "CUDA transcription runtime error (%s); reloading CPU int8",
                    exc,
                )
                cpu_model = self._reload_cpu_model(generation)
                if cpu_model is None:
                    return
                self._transcribe_segment(
                    cpu_model,
                    segment,
                    generation,
                    _allow_cuda_retry=False,
                )
                return
            raise

        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        if not text:
            return

        with self._lock:
            if generation != self._generation or not self._listening:
                return

        detected = getattr(info, "language", None)
        if self._callbacks.on_transcript is not None:
            self._callbacks.on_transcript(text, True, detected)
