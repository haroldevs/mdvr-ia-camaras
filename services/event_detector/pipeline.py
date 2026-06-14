"""Pipeline completo: video -> eventos JSON.

Conecta los modulos para procesar un video frame por frame muestreado
a `SAMPLE_FPS`:

  video_reader -> identify_driver_in_frame -> analyze_driver_state
               -> PhoneEventDetector / SustainedEventDetector(ojos, bostezo)
               -> CooldownTracker -> EventJournal

Tres tipos de evento de salida: `phone_use`, `closed_eyes`, `yawn`.

Criterios clave:
- Si no se detecta chofer, se saltan los pasos pesados y se reinician
  los detectores (la racha sostenida no debe cruzar ausencias del chofer).
- Ojos cerrados y bostezo no se disparan al primer frame: requieren
  varias muestras consecutivas (config CLOSED_EYES/YAWN_MIN_CONSECUTIVE).
- Cooldown por tipo de evento para no inundar el JSON.
- Logs SOLO a archivo, nunca a consola.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config.config import (
    CLOSED_EYES_EVENT_COOLDOWN_S,
    CLOSED_EYES_MIN_CONSECUTIVE_SAMPLES,
    EVENTS_DIR,
    EYE_MODEL_PATH,
    FACE_LANDMARKER_MODEL,
    LOGS_DIR,
    MIN_PERSON_CONFIDENCE,
    MIN_PHONE_CONFIDENCE,
    PHONE_EVENT_COOLDOWN_S,
    SAMPLE_FPS,
    YAWN_EVENT_COOLDOWN_S,
    YAWN_MIN_CONSECUTIVE_SAMPLES,
    YAWN_MODEL_PATH,
    YOLO_GENERAL_MODEL,
)
from services.driver_crop import (
    DriverCropResult,
    identify_driver_in_frame,
    load_model,
)
from services.driver_state import (
    DriverStateResult,
    EyeYawnDetector,
    FaceMeshDetector,
    analyze_driver_state,
)
from services.event_detector.cooldown import CooldownTracker
from services.event_detector.event_journal import EventJournal
from services.event_detector.event_record import (
    CLOSED_EYES_EVENT_TYPE,
    CLOSED_EYES_SUBTYPE,
    PHONE_EVENT_TYPE,
    YAWN_EVENT_TYPE,
    YAWN_SUBTYPE,
    EventRecord,
)
from services.event_detector.phone_event import PhoneEventDetector
from services.event_detector.sustained_event import (
    SustainedEventConfig,
    SustainedEventDetector,
)
from services.logging_setup import setup_file_logger
from services.video_reader import VideoFrame, iter_video_frames


@dataclass(frozen=True)
class ProcessVideoResult:
    """Resumen final del procesamiento para mostrar al usuario."""

    video_path: Path
    events_path: Path
    log_path: Path
    sampled_frames: int
    total_events: int


@dataclass(frozen=True)
class _Detectors:
    """Detectores con estado, agrupados para pasarlos juntos por frame."""

    phone: PhoneEventDetector
    closed_eyes: SustainedEventDetector
    yawn: SustainedEventDetector
    eye_yawn: EyeYawnDetector

    def reset_sustained(self) -> None:
        """Reinicia el estado que no debe cruzar ausencias del chofer."""
        self.closed_eyes.reset()
        self.yawn.reset()
        self.eye_yawn.reset()


def process_video(video_path: Path) -> ProcessVideoResult:
    """Procesa un video completo y devuelve rutas de salida + estadisticas."""
    video_path = video_path.resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"No existe el video: {video_path}")

    video_stem = video_path.stem
    log_path = LOGS_DIR / f"{video_stem}.log"
    events_path = EVENTS_DIR / f"{video_stem}.json"

    logger = setup_file_logger(log_path, level=logging.DEBUG)
    logger.info("=== inicio procesamiento ===")
    logger.info("video: %s", video_path)
    logger.info(
        "sample_fps=%.2f closed_eyes_min=%d yawn_min=%d "
        "cooldown_phone=%.0fs cooldown_eyes=%.0fs cooldown_yawn=%.0fs",
        SAMPLE_FPS,
        CLOSED_EYES_MIN_CONSECUTIVE_SAMPLES,
        YAWN_MIN_CONSECUTIVE_SAMPLES,
        PHONE_EVENT_COOLDOWN_S,
        CLOSED_EYES_EVENT_COOLDOWN_S,
        YAWN_EVENT_COOLDOWN_S,
    )

    # --- Inicializacion de modelos (una vez, reutilizados por frame) ---
    # YOLO general: lo usan driver_crop (persona) y phone_detector (celular).
    yolo_general = load_model(YOLO_GENERAL_MODEL)
    logger.info("cargando detector de landmarks y modelos de ojos/bostezo...")
    face_detector = FaceMeshDetector(model_path=FACE_LANDMARKER_MODEL)
    eye_yawn_detector = EyeYawnDetector(
        eye_model_path=EYE_MODEL_PATH,
        yawn_model_path=YAWN_MODEL_PATH,
    )

    # --- Estado del pipeline ---
    journal = EventJournal(video_name=video_path.name, output_path=events_path)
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

    sampled_frames = 0
    no_driver_streak = 0

    try:
        for video_frame in iter_video_frames(video_path, target_fps=SAMPLE_FPS):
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
        logger.info(
            "=== fin procesamiento: %d frames muestreados, %d eventos ===",
            sampled_frames,
            len(journal.events),
        )

    return ProcessVideoResult(
        video_path=video_path,
        events_path=events_path,
        log_path=log_path,
        sampled_frames=sampled_frames,
        total_events=len(journal.events),
    )


def _process_frame(
    video_frame: VideoFrame,
    yolo_general: Any,
    face_detector: FaceMeshDetector,
    detectors: _Detectors,
    cooldown: CooldownTracker,
    journal: EventJournal,
    logger: logging.Logger,
    no_driver_streak: int,
) -> int:
    """Procesa un frame. Devuelve el nuevo `no_driver_streak`.

    Aisla `try/except` para que un frame fallido no detenga el pipeline.
    """
    ts = video_frame.timestamp_s
    frame_idx = video_frame.index

    crop_result = _safe_identify_driver(video_frame.image, yolo_general, logger, ts)
    if crop_result is None:
        return no_driver_streak  # error ya logueado

    if crop_result.driver is None or crop_result.crop is None:
        if no_driver_streak == 0:
            logger.info("chofer fuera del cuadro @ t=%.2fs", ts)
        # Reset: la racha sostenida no debe cruzar ausencias del chofer.
        detectors.reset_sustained()
        return no_driver_streak + 1

    if no_driver_streak > 0:
        logger.info(
            "chofer reaparece @ t=%.2fs (ausente %d muestras)", ts, no_driver_streak
        )

    state = _safe_analyze_state(
        crop_result=crop_result,
        full_frame=video_frame.image,
        face_detector=face_detector,
        eye_yawn_detector=detectors.eye_yawn,
        yolo_general=yolo_general,
        logger=logger,
        ts=ts,
    )
    if state is None:
        return 0

    logger.debug(
        "t=%.2fs face=%s eyes_closed=%s eye_conf=%.2f yawn=%s yawn_conf=%.2f "
        "phone=%s phone_conf=%.2f",
        ts,
        state.face_detected,
        state.eyes_closed,
        state.eye_confidence,
        state.yawn,
        state.yawn_confidence,
        state.phone_detected,
        state.phone_confidence,
    )

    # --- Evento: uso de celular (no depende del rostro) ---
    phone_event = detectors.phone.evaluate(state, ts, frame_idx)
    if phone_event is not None and cooldown.can_fire(
        PHONE_EVENT_TYPE, ts, PHONE_EVENT_COOLDOWN_S
    ):
        _emit(journal, cooldown, logger, phone_event)

    # Ojos/bostezo solo son confiables si se detecto el rostro. Si no, no
    # acumulamos ni reiniciamos: la racha queda congelada hasta el proximo
    # frame con rostro (tolera frames sueltos sin deteccion).
    if not state.face_detected:
        return 0

    # --- Evento: ojos cerrados sostenidos (microsueno) ---
    eyes_event = detectors.closed_eyes.evaluate(
        state.eyes_closed, state.eye_confidence, ts, frame_idx
    )
    if eyes_event is not None and cooldown.can_fire(
        CLOSED_EYES_EVENT_TYPE, ts, CLOSED_EYES_EVENT_COOLDOWN_S
    ):
        _emit(journal, cooldown, logger, eyes_event)

    # --- Evento: bostezo sostenido ---
    yawn_event = detectors.yawn.evaluate(
        state.yawn, state.yawn_confidence, ts, frame_idx
    )
    if yawn_event is not None and cooldown.can_fire(
        YAWN_EVENT_TYPE, ts, YAWN_EVENT_COOLDOWN_S
    ):
        _emit(journal, cooldown, logger, yawn_event)

    return 0


def _safe_identify_driver(
    frame: Any,
    yolo_general: Any,
    logger: logging.Logger,
    ts: float,
) -> DriverCropResult | None:
    try:
        return identify_driver_in_frame(
            image=frame, model=yolo_general, min_confidence=MIN_PERSON_CONFIDENCE
        )
    except Exception:
        logger.exception("error en driver_crop @ t=%.2fs", ts)
        return None


def _safe_analyze_state(
    crop_result: DriverCropResult,
    full_frame: Any,
    face_detector: FaceMeshDetector,
    eye_yawn_detector: EyeYawnDetector,
    yolo_general: Any,
    logger: logging.Logger,
    ts: float,
) -> DriverStateResult | None:
    try:
        return analyze_driver_state(
            crop=crop_result.crop,
            full_frame=full_frame,
            face_detector=face_detector,
            eye_yawn_detector=eye_yawn_detector,
            phone_yolo_model=yolo_general,
            phone_min_confidence=MIN_PHONE_CONFIDENCE,
        )
    except Exception:
        logger.exception("error en driver_state @ t=%.2fs", ts)
        return None


def _emit(
    journal: EventJournal,
    cooldown: CooldownTracker,
    logger: logging.Logger,
    event: EventRecord,
) -> None:
    journal.append(event)
    cooldown.mark_fired(event.type, event.timestamp_s)
    logger.info(
        "EVENT %s:%s @ t=%.2fs details=%s",
        event.type,
        event.subtype,
        event.timestamp_s,
        event.details,
    )
