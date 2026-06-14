"""Estado del chofer en un frame.

Estructura unificada que entrega el orquestador `state_monitor`, con las
tres senales que consumen los detectores de evento:
- ojos cerrados (modelo detecteye sobre ambos ojos)
- bostezo       (modelo detectyawn sobre la boca)
- uso de celular (YOLO COCO sobre el frame completo)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DriverStateResult:
    """Resultado del analisis por frame del estado del chofer."""

    # True solo si MediaPipe encontro el rostro en el crop. Si es False, las
    # senales de ojos/boca no son confiables y el pipeline las ignora.
    face_detected: bool

    # Ojos cerrados (ambos)
    eyes_closed: bool
    eye_confidence: float

    # Bostezo
    yawn: bool
    yawn_confidence: float

    # Uso de celular
    phone_detected: bool
    phone_confidence: float
    phone_box: tuple[int, int, int, int] | None


def empty_result() -> DriverStateResult:
    """Resultado neutro cuando no se detecta rostro ni celular."""
    return DriverStateResult(
        face_detected=False,
        eyes_closed=False,
        eye_confidence=0.0,
        yawn=False,
        yawn_confidence=0.0,
        phone_detected=False,
        phone_confidence=0.0,
        phone_box=None,
    )
