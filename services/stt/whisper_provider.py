"""Lazy-loaded faster-whisper + WASAPI loopback / microphone streaming STT provider."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import queue
import threading
import time
from typing import Any

import numpy as np

from services.stt.base import STTProvider

logger = logging.getLogger(__name__)

_SIGNAL_RMS_THRESHOLD = 0.004
_LEVEL_EMIT_INTERVAL_S = 0.06


def detect_whisper_device() -> tuple[str, str]:
    """Return ('cuda', 'int8_float16') when CUDA is available, else ('cpu', 'int8')."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "int8_float16"
    except Exception:  # noqa: BLE001
        pass
    return "cpu", "int8"


def compute_rms(samples: np.ndarray) -> float:
    """Return root-mean-square amplitude of a float32 mono buffer."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float32))))


def scale_rms_level(rms: float) -> float:
    """Map raw RMS amplitude into a responsive 0.0..1.0 meter level."""
    if rms <= 0.0:
        return 0.0
    return max(0.0, min(1.0, float(rms) * 5.0))


def resample_to_16k_mono(
    samples: np.ndarray,
    src_rate: int,
    channels: int = 1,
    target_rate: int = 16000,
) -> np.ndarray:
    """Convert interleaved/planar multi-channel audio at src_rate to mono float32 at target_rate."""
    arr = np.asarray(samples)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)

    if np.issubdtype(arr.dtype, np.integer):
        max_abs = float(max(abs(np.iinfo(arr.dtype).min), np.iinfo(arr.dtype).max))
        float_arr = arr.astype(np.float32) / (32768.0 if arr.dtype == np.int16 else max_abs)
    else:
        float_arr = arr.astype(np.float32, copy=False)

    ch = max(1, int(channels))
    if float_arr.ndim == 1:
        if ch > 1:
            usable = (float_arr.size // ch) * ch
            if usable == 0:
                return np.empty(0, dtype=np.float32)
            mono = float_arr[:usable].reshape(-1, ch).mean(axis=1)
        else:
            mono = float_arr
    elif float_arr.ndim >= 2:
        mono = float_arr.mean(axis=1)
    else:
        mono = float_arr.reshape(-1)

    mono = np.asarray(mono, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return mono

    src = max(1, int(src_rate))
    dst = max(1, int(target_rate))
    if src == dst:
        return mono

    out_len = max(1, int(round(mono.size * (float(dst) / float(src)))))
    if mono.size == 1:
        return np.full(out_len, mono[0], dtype=np.float32)

    x_old = np.linspace(0.0, float(mono.size - 1), num=mono.size)
    x_new = np.linspace(0.0, float(mono.size - 1), num=out_len)
    return np.interp(x_new, x_old, mono).astype(np.float32)


@dataclass(frozen=True, slots=True)
class AudioDeviceInfo:
    """Describes a selectable WASAPI loopback or microphone input device."""

    index: int
    name: str
    sample_rate: int
    channels: int
    is_loopback: bool
    is_default: bool = False


def _match_device_by_name(
    devices: list[AudioDeviceInfo],
    device_name: str,
) -> AudioDeviceInfo | None:
    target = device_name.strip().lower()
    if not target:
        for dev in devices:
            if dev.is_default:
                return dev
        return devices[0] if devices else None

    for dev in devices:
        if dev.name.strip().lower() == target:
            return dev
    for dev in devices:
        if target in dev.name.strip().lower():
            return dev
    for dev in devices:
        if dev.is_default:
            return dev
    return devices[0] if devices else None


def list_audio_devices(source: str) -> list[AudioDeviceInfo]:
    """Enumerate available Windows WASAPI loopback devices or microphones safely."""
    normalized = "microphone" if source == "microphone" else "system_loopback"
    if normalized == "system_loopback":
        return _list_loopback_devices()
    return _list_microphone_devices()


def _list_loopback_devices() -> list[AudioDeviceInfo]:
    try:
        import pyaudiowpatch as pyaudio
    except ImportError:
        return []

    pa = None
    try:
        pa = pyaudio.PyAudio()
        default_idx: int | None = None
        try:
            default_info = pa.get_default_wasapi_loopback()
            if isinstance(default_info, dict) and "index" in default_info:
                default_idx = int(default_info["index"])
        except Exception:  # noqa: BLE001
            default_idx = None

        devices: list[AudioDeviceInfo] = []
        seen_indices: set[int] = set()
        generator = getattr(pa, "get_loopback_device_info_generator", None)
        if generator is not None:
            for info in generator():
                if not isinstance(info, dict):
                    continue
                idx = int(info.get("index", -1))
                if idx < 0 or idx in seen_indices:
                    continue
                seen_indices.add(idx)
                devices.append(
                    AudioDeviceInfo(
                        index=idx,
                        name=str(info.get("name", f"Loopback {idx}")).strip(),
                        sample_rate=max(8000, int(float(info.get("defaultSampleRate", 48000)))),
                        channels=max(1, int(info.get("maxInputChannels", 2))),
                        is_loopback=True,
                        is_default=(default_idx is not None and idx == default_idx),
                    )
                )
        if not devices and default_idx is not None:
            devices.append(
                AudioDeviceInfo(
                    index=default_idx,
                    name=str(default_info.get("name", f"Loopback {default_idx}")).strip(),
                    sample_rate=max(8000, int(float(default_info.get("defaultSampleRate", 48000)))),
                    channels=max(1, int(default_info.get("maxInputChannels", 2))),
                    is_loopback=True,
                    is_default=True,
                )
            )
        devices.sort(key=lambda d: (not d.is_default, d.name.lower()))
        return devices
    except Exception:  # noqa: BLE001
        return []
    finally:
        if pa is not None:
            try:
                pa.terminate()
            except Exception:  # noqa: BLE001
                pass


def _list_microphone_devices() -> list[AudioDeviceInfo]:
    devices: list[AudioDeviceInfo] = []
    try:
        import sounddevice as sd

        raw_default = getattr(sd.default, "device", None)
        default_idx: int | None = None
        if isinstance(raw_default, (list, tuple)) and raw_default:
            if raw_default[0] is not None and int(raw_default[0]) >= 0:
                default_idx = int(raw_default[0])
        elif isinstance(raw_default, int) and raw_default >= 0:
            default_idx = int(raw_default)

        for idx, info in enumerate(sd.query_devices()):
            max_in = int(info.get("max_input_channels", info.get("maxInputChannels", 0)))
            if max_in <= 0:
                continue
            dev_idx = int(info.get("index", idx))
            name = str(info.get("name", f"Microphone {dev_idx}")).strip()
            rate = int(float(info.get("default_samplerate", info.get("defaultSampleRate", 16000))))
            devices.append(
                AudioDeviceInfo(
                    index=dev_idx,
                    name=name,
                    sample_rate=max(8000, rate),
                    channels=min(2, max(1, max_in)),
                    is_loopback=False,
                    is_default=(default_idx is not None and dev_idx == default_idx),
                )
            )
        devices.sort(key=lambda d: (not d.is_default, d.name.lower()))
        if devices:
            return devices
    except Exception:  # noqa: BLE001
        pass

    try:
        import pyaudiowpatch as pyaudio
    except ImportError:
        return []

    pa = None
    try:
        pa = pyaudio.PyAudio()
        default_idx = None
        try:
            def_in = pa.get_default_input_device_info()
            if isinstance(def_in, dict) and "index" in def_in:
                default_idx = int(def_in["index"])
        except Exception:  # noqa: BLE001
            default_idx = None

        count = int(pa.get_device_count())
        for idx in range(count):
            info = pa.get_device_info_by_index(idx)
            if bool(info.get("isLoopbackDevice", False)):
                continue
            max_in = int(info.get("maxInputChannels", 0))
            if max_in <= 0:
                continue
            devices.append(
                AudioDeviceInfo(
                    index=idx,
                    name=str(info.get("name", f"Microphone {idx}")).strip(),
                    sample_rate=max(8000, int(float(info.get("defaultSampleRate", 16000)))),
                    channels=min(2, max(1, max_in)),
                    is_loopback=False,
                    is_default=(default_idx is not None and idx == default_idx),
                )
            )
        devices.sort(key=lambda d: (not d.is_default, d.name.lower()))
        return devices
    except Exception:  # noqa: BLE001
        return []
    finally:
        if pa is not None:
            try:
                pa.terminate()
            except Exception:  # noqa: BLE001
                pass


def _stream_audio_chunks(
    source: str,
    device_name: str,
    target_rate: int,
    stop_event: threading.Event,
    on_frame: Callable[[np.ndarray], None],
    *,
    on_ready: Callable[[], None] | None = None,
) -> None:
    """Open WASAPI loopback or microphone stream and push 16 kHz mono frames until stopped."""
    normalized = "microphone" if source == "microphone" else "system_loopback"
    if normalized == "system_loopback":
        _stream_wasapi_loopback(
            device_name,
            target_rate,
            stop_event,
            on_frame,
            on_ready=on_ready,
        )
    else:
        _stream_microphone(
            device_name,
            target_rate,
            stop_event,
            on_frame,
            on_ready=on_ready,
        )


def _stream_wasapi_loopback(
    device_name: str,
    target_rate: int,
    stop_event: threading.Event,
    on_frame: Callable[[np.ndarray], None],
    *,
    on_ready: Callable[[], None] | None = None,
) -> None:
    try:
        import pyaudiowpatch as pyaudio
    except ImportError as exc:
        raise RuntimeError(
            "System Audio loopback requires pyaudiowpatch"
        ) from exc

    devices = _list_loopback_devices()
    chosen = _match_device_by_name(devices, device_name)
    if chosen is None:
        raise RuntimeError("No Windows WASAPI loopback device found")

    pa = pyaudio.PyAudio()
    stream: Any = None
    src_rate = max(8000, chosen.sample_rate)
    channels = max(1, chosen.channels)
    frames_per_buffer = max(512, int(src_rate * 0.1))

    try:
        stream_format = pyaudio.paFloat32
        np_dtype = np.float32

        def _make_callback(dtype_in: Any):
            def callback(in_data: bytes, _frame_count: int, _time_info: Any, _status: Any):
                if stop_event.is_set():
                    return (None, pyaudio.paComplete)
                if in_data:
                    raw = np.frombuffer(in_data, dtype=dtype_in)
                    mono = resample_to_16k_mono(
                        raw,
                        src_rate=src_rate,
                        channels=channels,
                        target_rate=target_rate,
                    )
                    if mono.size > 0:
                        on_frame(mono)
                return (None, pyaudio.paContinue)

            return callback

        try:
            stream = pa.open(
                format=stream_format,
                channels=channels,
                rate=src_rate,
                input=True,
                input_device_index=chosen.index,
                frames_per_buffer=frames_per_buffer,
                stream_callback=_make_callback(np_dtype),
            )
        except Exception:
            # Fallback to 16-bit integer PCM if device rejects float32
            stream_format = pyaudio.paInt16
            np_dtype = np.int16
            stream = pa.open(
                format=stream_format,
                channels=channels,
                rate=src_rate,
                input=True,
                input_device_index=chosen.index,
                frames_per_buffer=frames_per_buffer,
                stream_callback=_make_callback(np_dtype),
            )

        if hasattr(stream, "start_stream"):
            stream.start_stream()
        if on_ready is not None:
            on_ready()

        while not stop_event.is_set():
            stop_event.wait(0.1)
    finally:
        if stream is not None:
            try:
                if hasattr(stream, "stop_stream"):
                    stream.stop_stream()
            except Exception:  # noqa: BLE001
                pass
            try:
                stream.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            pa.terminate()
        except Exception:  # noqa: BLE001
            pass


def _stream_microphone(
    device_name: str,
    target_rate: int,
    stop_event: threading.Event,
    on_frame: Callable[[np.ndarray], None],
    *,
    on_ready: Callable[[], None] | None = None,
) -> None:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("Microphone capture requires sounddevice") from exc

    devices = _list_microphone_devices()
    chosen = _match_device_by_name(devices, device_name) if (device_name.strip() or devices) else None
    device_idx = chosen.index if chosen is not None and not chosen.is_loopback else None
    capture_rate = target_rate

    def _run_sd_stream(rate: int, ch: int) -> None:
        def callback(
            indata: np.ndarray,
            _frames: int,
            _time_info: object,
            status: object,
        ) -> None:
            if status:
                logger.debug("sounddevice status: %s", status)
            if stop_event.is_set():
                return
            mono = resample_to_16k_mono(
                indata,
                src_rate=rate,
                channels=ch,
                target_rate=target_rate,
            )
            if mono.size > 0:
                on_frame(mono)

        with sd.InputStream(
            device=device_idx,
            samplerate=rate,
            channels=ch,
            dtype="float32",
            blocksize=max(256, int(rate * 0.1)),
            callback=callback,
        ):
            if on_ready is not None:
                on_ready()
            while not stop_event.is_set():
                stop_event.wait(0.1)

    try:
        _run_sd_stream(capture_rate, 1)
    except Exception:
        if chosen is not None and chosen.sample_rate != target_rate:
            _run_sd_stream(chosen.sample_rate, min(2, max(1, chosen.channels)))
        else:
            raise


class AudioLevelMonitor:
    """Lightweight audio input RMS meter for Settings without loading Whisper."""

    def __init__(
        self,
        on_level: Callable[[float], None],
        on_error: Callable[[str], None] | None = None,
        *,
        sample_rate: int = 16000,
    ) -> None:
        self._on_level = on_level
        self._on_error = on_error
        self._sample_rate = sample_rate
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._last_emit = 0.0

    def start(self, source: str, device_name: str = "") -> None:
        """Start monitoring RMS input levels for the given audio source."""
        self.stop()
        with self._lock:
            self._stop_event = threading.Event()
            stop_event = self._stop_event
            worker = threading.Thread(
                target=self._run,
                args=(source, device_name, stop_event),
                daemon=True,
            )
            self._worker = worker
        worker.start()

    def stop(self) -> None:
        """Stop monitoring input levels cleanly."""
        with self._lock:
            self._stop_event.set()
            worker = self._worker
            self._worker = None
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=0.5)
        try:
            self._on_level(0.0)
        except Exception:  # noqa: BLE001
            pass

    def _handle_frame(self, frame: np.ndarray) -> None:
        now = time.monotonic()
        if now - self._last_emit < _LEVEL_EMIT_INTERVAL_S:
            return
        self._last_emit = now
        level = scale_rms_level(compute_rms(frame))
        self._on_level(level)

    def _run(self, source: str, device_name: str, stop_event: threading.Event) -> None:
        try:
            _stream_audio_chunks(
                source,
                device_name,
                self._sample_rate,
                stop_event,
                self._handle_frame,
            )
        except Exception as exc:  # noqa: BLE001
            if not stop_event.is_set() and self._on_error is not None:
                self._on_error(str(exc) or "Audio device unavailable")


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

        rms = compute_rms(samples)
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
    """Streaming EN/FR dictation via faster-whisper + WASAPI loopback or microphone."""

    def __init__(
        self,
        model_size: str = "base.en",
        *,
        audio_source: str = "system_loopback",
        device_name: str = "",
        sample_rate: int = 16000,
        silence_notice_s: float = 3.5,
    ) -> None:
        super().__init__()
        self._model_size = model_size.strip() or "base.en"
        self._audio_source = (
            "microphone" if audio_source == "microphone" else "system_loopback"
        )
        self._device_name = device_name.strip()
        self._sample_rate = sample_rate
        self._silence_notice_s = max(0.5, float(silence_notice_s))

        self._lock = threading.Lock()
        self._listening = False
        self._generation = 0
        self._language: str | None = None

        self._model: object | None = None
        self._loaded_model_size: str | None = None
        self._active_device: str = "cpu"
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._level_callback: Callable[[float], None] | None = None

    @property
    def audio_source(self) -> str:
        with self._lock:
            return self._audio_source

    @property
    def device_name(self) -> str:
        with self._lock:
            return self._device_name

    def set_model_size(self, model_size: str) -> None:
        """Update target Whisper model size (lazy-reloaded on next start())."""
        cleaned = model_size.strip() or "base.en"
        with self._lock:
            self._model_size = cleaned

    def set_audio_source(self, audio_source: str, device_name: str = "") -> None:
        """Select 'system_loopback' or 'microphone' and optional device name."""
        normalized = "microphone" if audio_source == "microphone" else "system_loopback"
        with self._lock:
            self._audio_source = normalized
            self._device_name = device_name.strip()

    def set_level_callback(self, callback: Callable[[float], None] | None) -> None:
        """Register an auxiliary RMS level callback (called alongside callbacks.on_level)."""
        with self._lock:
            self._level_callback = callback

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

        self._emit_level(0.0)
        if was_listening and self._callbacks.on_stopped is not None:
            self._callbacks.on_stopped()

    def _emit_status(self, generation: int, text: str) -> None:
        with self._lock:
            if generation != self._generation or not self._listening:
                return
        if self._callbacks.on_status is not None:
            self._callbacks.on_status(text)

    def _emit_level(self, level: float) -> None:
        with self._lock:
            aux_cb = self._level_callback
        if self._callbacks.on_level is not None:
            self._callbacks.on_level(level)
        if aux_cb is not None:
            aux_cb(level)

    def _ensure_model_loaded(self, generation: int) -> object | None:
        with self._lock:
            target_size = self._model_size
            if self._model is not None and self._loaded_model_size == target_size:
                return self._model

        self._emit_status(generation, "Model loading…")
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

    def _listening_status_label(self, source: str) -> str:
        return (
            "Listening (Microphone)…"
            if source == "microphone"
            else "Listening (System Audio)…"
        )

    def _listen_loop(self, generation: int, stop_event: threading.Event) -> None:
        try:
            model = self._ensure_model_loaded(generation)
            if model is None or stop_event.is_set():
                return

            with self._lock:
                source = self._audio_source
                device_name = self._device_name

            listening_label = self._listening_status_label(source)
            audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=128)
            chunker = EnergyVADChunker(sample_rate=self._sample_rate)

            capture_error: list[BaseException] = []
            capture_stop = threading.Event()

            def enqueue_frame(mono_16k: np.ndarray) -> None:
                if stop_event.is_set() or capture_stop.is_set():
                    return
                try:
                    audio_queue.put_nowait(mono_16k)
                except queue.Full:
                    pass

            def on_stream_ready() -> None:
                self._emit_status(generation, listening_label)

            def capture_worker() -> None:
                try:
                    _stream_audio_chunks(
                        source,
                        device_name,
                        self._sample_rate,
                        capture_stop,
                        enqueue_frame,
                        on_ready=on_stream_ready,
                    )
                except BaseException as exc:  # noqa: BLE001
                    capture_error.append(exc)
                    capture_stop.set()

            cap_thread = threading.Thread(target=capture_worker, daemon=True)
            cap_thread.start()

            last_signal_ts = time.monotonic()
            last_level_ts = 0.0
            showing_silence_notice = False
            saw_speech_transcript = False

            try:
                while not stop_event.is_set() and not capture_stop.is_set():
                    if capture_error:
                        raise capture_error[0]
                    try:
                        frame = audio_queue.get(timeout=0.1)
                    except queue.Empty:
                        now = time.monotonic()
                        if now - last_level_ts >= _LEVEL_EMIT_INTERVAL_S:
                            last_level_ts = now
                            self._emit_level(0.0)
                        if (
                            not showing_silence_notice
                            and not saw_speech_transcript
                            and now - last_signal_ts >= self._silence_notice_s
                        ):
                            showing_silence_notice = True
                            self._emit_status(generation, "No audio signal")
                        continue

                    rms = compute_rms(frame)
                    now = time.monotonic()
                    if now - last_level_ts >= _LEVEL_EMIT_INTERVAL_S:
                        last_level_ts = now
                        self._emit_level(scale_rms_level(rms))

                    if rms >= _SIGNAL_RMS_THRESHOLD:
                        last_signal_ts = now
                        if showing_silence_notice:
                            showing_silence_notice = False
                            self._emit_status(generation, listening_label)
                    elif (
                        not showing_silence_notice
                        and not saw_speech_transcript
                        and now - last_signal_ts >= self._silence_notice_s
                    ):
                        showing_silence_notice = True
                        self._emit_status(generation, "No audio signal")

                    for segment in chunker.push(frame):
                        if stop_event.is_set() or capture_stop.is_set():
                            break
                        if self._transcribe_segment(model, segment, generation):
                            saw_speech_transcript = True
                            if showing_silence_notice:
                                showing_silence_notice = False
                                self._emit_status(generation, listening_label)

                if capture_error:
                    raise capture_error[0]

                if not stop_event.is_set():
                    tail = chunker.flush()
                    if tail is not None:
                        self._transcribe_segment(model, tail, generation)
            finally:
                capture_stop.set()
                cap_thread.join(timeout=0.8)
                self._emit_level(0.0)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                still_current = generation == self._generation
                if still_current:
                    self._listening = False
            if still_current:
                logger.warning("FasterWhisperSTTProvider error: %s", exc)
                if self._callbacks.on_error is not None:
                    self._callbacks.on_error(str(exc) or "Audio capture error")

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
    ) -> bool:
        with self._lock:
            if generation != self._generation or not self._listening:
                return False
            language = self._language
            active_device = self._active_device
            loaded_size = self._loaded_model_size or self._model_size

        # English-only models (.en) require language="en" cleanly
        if loaded_size.endswith(".en"):
            effective_language: str | None = "en"
        else:
            effective_language = language

        try:
            segments_iter, info = model.transcribe(  # type: ignore[attr-defined]
                segment,
                language=effective_language,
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
                    return False
                return self._transcribe_segment(
                    cpu_model,
                    segment,
                    generation,
                    _allow_cuda_retry=False,
                )
            raise

        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        if not text:
            return False

        with self._lock:
            if generation != self._generation or not self._listening:
                return False

        detected = getattr(info, "language", None) or (
            "en" if loaded_size.endswith(".en") else None
        )
        if self._callbacks.on_transcript is not None:
            self._callbacks.on_transcript(text, True, detected)
        return True
