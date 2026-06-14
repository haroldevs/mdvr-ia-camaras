"""Paquete `driver_state`: analisis del estado del chofer por frame.

Trabaja sobre el crop del chofer (de `services.driver_crop`) y el frame
completo, y produce tres senales:

- `eye_yawn_detector`: ojos cerrados / bostezo con dos modelos YOLO
  (`detecteye` / `detectyawn`), siguiendo el repo de referencia
  `tyrerodr/real-time-drowsy-driving-detection`. MediaPipe (`face_landmarker`)
  recorta las ROIs de ojos y boca antes de clasificarlas (`roi`).
- `phone_detector`: deteccion de celular con YOLO11n (COCO).

El orquestador `analyze_driver_state` entrega un `DriverStateResult`
plano que el `event_detector` consume para emitir los eventos.
"""

from services.driver_state.eye_yawn_detector import (
    EyeYawnDetector,
    EyeYawnReading,
)
from services.driver_state.face_landmarker import FaceMeshDetector, Point
from services.driver_state.phone_detector import (
    DEFAULT_MIN_PHONE_CONFIDENCE,
    PhoneDetection,
    detect_phone,
)
from services.driver_state.result import DriverStateResult, empty_result
from services.driver_state.roi import RoiRegions, extract_rois
from services.driver_state.state_monitor import analyze_driver_state

__all__ = [
    "DEFAULT_MIN_PHONE_CONFIDENCE",
    "DriverStateResult",
    "EyeYawnDetector",
    "EyeYawnReading",
    "FaceMeshDetector",
    "PhoneDetection",
    "Point",
    "RoiRegions",
    "analyze_driver_state",
    "detect_phone",
    "empty_result",
    "extract_rois",
]
