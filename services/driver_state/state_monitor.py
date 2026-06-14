"""Orquestador del paquete `driver_state`.

Recibe el crop del chofer + el frame completo y devuelve un
`DriverStateResult` unificado con las tres senales por frame:

1. Ojos cerrados y bostezo: MediaPipe recorta ojos/boca del crop y los
   modelos YOLO (`detecteye` / `detectyawn`) los clasifican.
2. Uso de celular: YOLO11n (COCO) sobre el frame completo (mejor recall
   que sobre el crop apretado del chofer).

Mantener las senales como un unico resultado permite que el pipeline
aguas arriba (detectores de evento) trabaje contra una estructura plana.
"""

from __future__ import annotations

from typing import Any

from ultralytics import YOLO

from services.driver_state.eye_yawn_detector import EyeYawnDetector
from services.driver_state.face_landmarker import FaceMeshDetector
from services.driver_state.phone_detector import detect_phone
from services.driver_state.result import DriverStateResult
from services.driver_state.roi import extract_rois


def analyze_driver_state(
    crop: Any,
    full_frame: Any,
    face_detector: FaceMeshDetector,
    eye_yawn_detector: EyeYawnDetector,
    phone_yolo_model: YOLO,
    phone_min_confidence: float,
) -> DriverStateResult:
    """Analiza el frame actual y devuelve el estado del chofer.

    Args:
        crop: ndarray BGR del recorte del chofer (driver_crop).
        full_frame: ndarray BGR del frame completo, usado por la deteccion
            de celular (mejor recall que sobre el crop).
        face_detector: detector de landmarks MediaPipe instanciado.
        eye_yawn_detector: detector YOLO de ojos/bostezo instanciado.
        phone_yolo_model: modelo YOLO11n (COCO) para celular.
        phone_min_confidence: umbral minimo para aceptar la deteccion de celular.
    """
    # El celular no depende del rostro: se evalua siempre sobre el frame.
    phone = detect_phone(phone_yolo_model, full_frame, min_confidence=phone_min_confidence)

    landmarks = face_detector.detect(crop)
    if landmarks is None:
        # Sin rostro confiable: solo reportamos la senal de celular.
        return DriverStateResult(
            face_detected=False,
            eyes_closed=False,
            eye_confidence=0.0,
            yawn=False,
            yawn_confidence=0.0,
            phone_detected=phone is not None,
            phone_confidence=phone.confidence if phone is not None else 0.0,
            phone_box=phone.box if phone is not None else None,
        )

    rois = extract_rois(crop, landmarks)
    reading = eye_yawn_detector.update(rois)

    return DriverStateResult(
        face_detected=True,
        eyes_closed=reading.eyes_closed,
        eye_confidence=reading.eye_confidence,
        yawn=reading.yawn,
        yawn_confidence=reading.yawn_confidence,
        phone_detected=phone is not None,
        phone_confidence=phone.confidence if phone is not None else 0.0,
        phone_box=phone.box if phone is not None else None,
    )
