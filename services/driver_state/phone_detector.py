"""Deteccion de celular (cell phone) usando YOLO sobre el frame completo.

La deteccion de celular es parte del "estado del chofer", junto con
los ojos cerrados y el bostezo. La heuristica es:

- COCO class id 67 = "cell phone" en modelos YOLO estandar (yolo11n).
- Se elige la deteccion con mayor confianza para reducir ruido en
  caso de detectar varios candidatos en el frame.

YOLO11n falla a detectar celulares en el crop apretado del chofer,
por eso el pipeline le pasa el frame completo: el modelo tiene mas
contexto y la deteccion mejora notablemente.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

from ultralytics import YOLO

CELL_PHONE_COCO_ID: int = 67
DEFAULT_MIN_PHONE_CONFIDENCE: float = 0.40


class PhoneDetection(NamedTuple):
    """Bbox y confianza de la deteccion mas fuerte de celular."""

    confidence: float
    box: tuple[int, int, int, int]


def detect_phone(
    model: YOLO,
    image: Any,
    min_confidence: float = DEFAULT_MIN_PHONE_CONFIDENCE,
) -> PhoneDetection | None:
    """Devuelve la deteccion de celular con mayor confianza, o None.

    `image` puede ser un ndarray BGR (frame en memoria) o un path.
    """
    source = str(image) if isinstance(image, Path) else image
    results = model(source, verbose=False)[0]

    best: PhoneDetection | None = None
    for raw_box in results.boxes:
        class_id = int(raw_box.cls[0])
        if class_id != CELL_PHONE_COCO_ID:
            continue

        confidence = float(raw_box.conf[0])
        if confidence < min_confidence:
            continue

        x1, y1, x2, y2 = (int(v) for v in raw_box.xyxy[0])
        candidate = PhoneDetection(confidence=confidence, box=(x1, y1, x2, y2))
        if best is None or candidate.confidence > best.confidence:
            best = candidate

    return best
