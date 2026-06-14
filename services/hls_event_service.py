"""Servicio de monitoreo HLS en tiempo real con reconexion robusta.

Consume un stream HLS, muestrea frames a `SAMPLE_FPS`, ejecuta el pipeline
de deteccion de eventos y persiste el JSON incremental en disco.
"""

from __future__ import annotations

import io
import logging
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from config.config import (
    CLOSED_EYES_EVENT_COOLDOWN_S,
    CLOSED_EYES_MIN_CONSECUTIVE_SAMPLES,
    EVENTS_DIR,
    EYE_MODEL_PATH,
    FACE_LANDMARKER_MODEL,
    LOGS_DIR,
    PHONE_EVENT_COOLDOWN_S,
    SAMPLE_FPS,
    YAWN_EVENT_COOLDOWN_S,
    YAWN_MIN_CONSECUTIVE_SAMPLES,
    YAWN_MODEL_PATH,
    YOLO_GENERAL_MODEL,
)
from services.driver_crop import load_model
from services.driver_state import EyeYawnDetector, FaceMeshDetector
from services.event_detector.cooldown import CooldownTracker
from services.event_detector.event_journal import EventJournal
from services.event_detector.event_record import (
    CLOSED_EYES_EVENT_TYPE,
    CLOSED_EYES_SUBTYPE,
    YAWN_EVENT_TYPE,
    YAWN_SUBTYPE,
)
from services.event_detector.phone_event import PhoneEventDetector
from services.event_detector.pipeline import _Detectors, _process_frame
from services.event_detector.sustained_event import (
    SustainedEventConfig,
    SustainedEventDetector,
)
from services.logging_setup import setup_file_logger
from services.video_reader import VideoFrame

DEFAULT_RECONNECT_DELAY_S: float = 3.0
_MAX_RECONNECT_DELAY_S: float = 60.0
DEFAULT_FFPROBE_TIMEOUT_S: float = 10.0
DEFAULT_FFMPEG_SHUTDOWN_TIMEOUT_S: float = 3.0
# Si no llega ningun frame en este tiempo, el stream se considera congelado.
_FRAME_READ_TIMEOUT_S: float = 30.0


@dataclass(frozen=True)
class StreamProcessResult:
    source_url: str
    stream_name: str
    events_path: Path
    log_path: Path
    sampled_frames: int
    total_events: int
    reconnect_count: int


class HLSEventService:
    """Supervisa un HLS y continua procesando cuando el stream reaparece."""

    def __init__(
        self,
        source_url: str,
        stream_name: str | None = None,
        reconnect_delay_s: float = DEFAULT_RECONNECT_DELAY_S,
        camera_id: int = 0,
    ) -> None:
        self._source_url = source_url
        self._stream_name = stream_name or _stream_name_from_url(source_url)
        self._reconnect_delay_s = reconnect_delay_s
        self._camera_id = camera_id

    def run(self, max_runtime_s: float | None = None) -> StreamProcessResult:
        events_path = EVENTS_DIR / f"{self._stream_name}.json"
        log_path = LOGS_DIR / f"{self._stream_name}.log"
        logger = setup_file_logger(
            log_path, level=logging.DEBUG, console=True, name=f"ia_camera.{self._stream_name}"
        )
        logger.info("=== inicio monitoreo HLS ===")
        logger.info("source_url: %s", self._source_url)
        logger.info("stream_name: %s", self._stream_name)
        logger.info(
            "sample_fps=%.2f reconnect_delay=%.1fs runtime_limit=%s",
            SAMPLE_FPS,
            self._reconnect_delay_s,
            "sin limite" if max_runtime_s is None else f"{max_runtime_s:.1f}s",
        )

        yolo_general = load_model(YOLO_GENERAL_MODEL)
        face_detector = FaceMeshDetector(model_path=FACE_LANDMARKER_MODEL)
        eye_yawn_detector = EyeYawnDetector(
            eye_model_path=EYE_MODEL_PATH,
            yawn_model_path=YAWN_MODEL_PATH,
        )

        journal = EventJournal(video_name=self._source_url, output_path=events_path, camera_id=self._camera_id)
        cooldown = CooldownTracker()
        detectors = _Detectors(
            phone=PhoneEventDetector(),
            closed_eyes=SustainedEventDetector(
                SustainedEventConfig(
                    event_type=CLOSED_EYES_EVENT_TYPE,
                    subtype=CLOSED_EYES_SUBTYPE,
                    min_consecutive_samples=CLOSED_EYES_MIN_CONSECUTIVE_SAMPLES,
                )
            ),
            yawn=SustainedEventDetector(
                SustainedEventConfig(
                    event_type=YAWN_EVENT_TYPE,
                    subtype=YAWN_SUBTYPE,
                    min_consecutive_samples=YAWN_MIN_CONSECUTIVE_SAMPLES,
                )
            ),
            eye_yawn=eye_yawn_detector,
        )

        service_started_at = time.monotonic()
        sampled_frames = 0
        reconnect_count = 0
        no_driver_streak = 0
        # La resolucion del stream no cambia; se sondea una sola vez y se reutiliza.
        cached_stream_size: tuple[int, int] | None = None
        current_delay = self._reconnect_delay_s

        try:
            while not _runtime_exceeded(service_started_at, max_runtime_s):
                if cached_stream_size is None:
                    cached_stream_size = _probe_stream_size(self._source_url, logger)

                if cached_stream_size is None:
                    reconnect_count += 1
                    logger.warning(
                        "no se pudo obtener tamano del stream; reintentando en %.1fs (intento %d)",
                        current_delay,
                        reconnect_count,
                    )
                    _sleep_with_runtime_limit(current_delay, service_started_at, max_runtime_s)
                    current_delay = min(current_delay * 2, _MAX_RECONNECT_DELAY_S)
                    continue

                reader = _open_stream_reader(self._source_url, cached_stream_size, logger)
                if reader is None:
                    reconnect_count += 1
                    logger.warning(
                        "no se pudo abrir el stream; reintentando en %.1fs (intento %d)",
                        current_delay,
                        reconnect_count,
                    )
                    detectors.reset_sustained()
                    no_driver_streak = 0
                    _sleep_with_runtime_limit(current_delay, service_started_at, max_runtime_s)
                    current_delay = min(current_delay * 2, _MAX_RECONNECT_DELAY_S)
                    continue

                logger.info("stream conectado")
                current_delay = self._reconnect_delay_s  # reset backoff al conectar
                try:
                    while not _runtime_exceeded(service_started_at, max_runtime_s):
                        frame = reader.read_frame()
                        if frame is None:
                            reconnect_count += 1
                            logger.warning(
                                "stream interrumpido; reintentando en %.1fs (intento %d)",
                                current_delay,
                                reconnect_count,
                            )
                            detectors.reset_sustained()
                            no_driver_streak = 0
                            break

                        timestamp_s = sampled_frames / SAMPLE_FPS
                        video_frame = VideoFrame(
                            index=sampled_frames,
                            timestamp_s=timestamp_s,
                            image=frame,
                        )
                        sampled_frames += 1
                        no_driver_streak = _process_frame(
                            video_frame=video_frame,
                            yolo_general=yolo_general,
                            face_detector=face_detector,
                            detectors=detectors,
                            cooldown=cooldown,
                            journal=journal,
                            logger=logger,
                            no_driver_streak=no_driver_streak,
                        )
                finally:
                    reader.close()

                if _runtime_exceeded(service_started_at, max_runtime_s):
                    break

                _sleep_with_runtime_limit(current_delay, service_started_at, max_runtime_s)
                current_delay = min(current_delay * 2, _MAX_RECONNECT_DELAY_S)
        finally:
            logger.info(
                "=== fin monitoreo HLS: %d frames muestreados, %d eventos, %d reconexiones ===",
                sampled_frames,
                len(journal.events),
                reconnect_count,
            )

        return StreamProcessResult(
            source_url=self._source_url,
            stream_name=self._stream_name,
            events_path=events_path,
            log_path=log_path,
            sampled_frames=sampled_frames,
            total_events=len(journal.events),
            reconnect_count=reconnect_count,
        )


def _stream_name_from_url(source_url: str) -> str:
    parsed = urlparse(source_url)
    candidate = Path(parsed.path).parent.name or Path(parsed.path).stem or "live_stream"
    normalized = re.sub(r"[^a-zA-Z0-9_-]+", "_", candidate).strip("_")
    return normalized or "live_stream"


class _FFmpegStreamReader:
    def __init__(
        self,
        process: subprocess.Popen[bytes],
        width: int,
        height: int,
    ) -> None:
        self._process = process
        self._width = width
        self._height = height
        self._frame_bytes = width * height * 3
        # Drenar stderr en un hilo daemon para evitar que el buffer se llene
        # y bloquee a ffmpeg mientras intentamos leer de stdout (deadlock).
        self._stderr_drainer = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_drainer.start()

    def _drain_stderr(self) -> None:
        try:
            if self._process.stderr:
                for _ in self._process.stderr:
                    pass
        except Exception:
            pass

    def read_frame(self) -> np.ndarray | None:
        if self._process.stdout is None:
            return None
        if self._process.poll() is not None:
            # El proceso ya termino; no hay mas frames.
            return None

        # Leer en un hilo con timeout para detectar streams congelados.
        # En Windows, select() no funciona con pipes, por eso usamos threading.
        result: list[bytes | None] = [None]
        read_error: list[bool] = [False]

        def _do_read() -> None:
            try:
                result[0] = _read_exact(self._process.stdout, self._frame_bytes)
            except Exception:
                read_error[0] = True

        reader_thread = threading.Thread(target=_do_read, daemon=True)
        reader_thread.start()
        reader_thread.join(timeout=_FRAME_READ_TIMEOUT_S)

        if reader_thread.is_alive():
            # Timeout: el stream esta congelado. Matar ffmpeg desbloquea el hilo.
            self._process.terminate()
            return None

        if read_error[0] or result[0] is None:
            return None

        return np.frombuffer(result[0], dtype=np.uint8).reshape((self._height, self._width, 3))

    def close(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=DEFAULT_FFMPEG_SHUTDOWN_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                self._process.kill()
                try:
                    self._process.wait(timeout=DEFAULT_FFMPEG_SHUTDOWN_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    pass

        for stream in (self._process.stdout, self._process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


def _open_stream_reader(
    source_url: str,
    stream_size: tuple[int, int],
    logger: logging.Logger,
) -> _FFmpegStreamReader | None:
    width, height = stream_size
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        # Reconectar solo ante cortes reales de red, NO en EOF normal de segmento.
        # -reconnect_at_eof y -reconnect_streamed rompen HLS porque cada segmento
        # termina con EOF de forma normal; activarlos provoca un bucle infinito.
        "-reconnect", "1",
        "-reconnect_delay_max", "5",
        # Timeout de socket: 15 s en microsegundos
        "-timeout", "15000000",
        # Descartar paquetes corruptos; nobuffer reduce latencia de inicio
        "-fflags", "nobuffer+discardcorrupt",
        "-i", source_url,
        "-vf", f"fps={SAMPLE_FPS}",
        "-an",
        "-pix_fmt", "bgr24",
        "-f", "rawvideo",
        "pipe:1",
    ]

    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError:
        logger.exception("no se pudo iniciar ffmpeg para leer el HLS")
        return None

    return _FFmpegStreamReader(process=process, width=width, height=height)


def _probe_stream_size(
    source_url: str, logger: logging.Logger
) -> tuple[int, int] | None:
    command = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0:s=x",
        source_url,
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            timeout=DEFAULT_FFPROBE_TIMEOUT_S,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        logger.warning("no se pudo consultar el tamano del stream HLS: %s", exc)
        return None

    raw_lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    raw_value = raw_lines[0] if raw_lines else ""
    try:
        width_text, height_text = raw_value.split("x", maxsplit=1)
        return int(width_text), int(height_text)
    except ValueError:
        logger.error("ffprobe devolvio un tamano invalido: %r", raw_value)
        return None


def _read_exact(stream: io.RawIOBase, size: int) -> bytes | None:
    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _runtime_exceeded(started_at: float, max_runtime_s: float | None) -> bool:
    if max_runtime_s is None:
        return False
    return (time.monotonic() - started_at) >= max_runtime_s


def _sleep_with_runtime_limit(
    sleep_s: float, started_at: float, max_runtime_s: float | None
) -> None:
    if max_runtime_s is None:
        time.sleep(sleep_s)
        return
    remaining_s = max_runtime_s - (time.monotonic() - started_at)
    if remaining_s <= 0:
        return
    time.sleep(min(sleep_s, remaining_s))
