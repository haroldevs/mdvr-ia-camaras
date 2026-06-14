"""Recorte de las regiones de interes (ROI) de ojos y boca.

Replica el recorte del repo de referencia
`tyrerodr/real-time-drowsy-driving-detection`, que usa 7 landmarks de
MediaPipe Face Mesh para acotar tres cajas:

- boca       -> entre los landmarks 187 (izq) y 411 (der) en X, y desde
                187 hasta 152 (menton) en Y.
- ojo derecho-> caja entre los landmarks 68 y 174.
- ojo izquierdo-> caja entre los landmarks 399 y 298.

Cada ROI se pasa luego a su modelo YOLO correspondiente.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from services.driver_state.face_landmarker import Point

# Indices de landmarks (MediaPipe Face Mesh) usados por el repo de referencia.
_MOUTH_LEFT: int = 187
_MOUTH_RIGHT: int = 411
_CHIN: int = 152
_RIGHT_EYE_A: int = 68
_RIGHT_EYE_B: int = 174
_LEFT_EYE_A: int = 399
_LEFT_EYE_B: int = 298


@dataclass(frozen=True)
class RoiRegions:
    """ROIs recortadas del crop del chofer. Cada una es un ndarray BGR o None.

    Es None cuando la caja resulto vacia o fuera de la imagen (en cuyo caso
    el detector mantiene el ultimo estado conocido para esa region).
    """

    mouth: Any | None
    right_eye: Any | None
    left_eye: Any | None


def _crop(image: Any, xa: int, ya: int, xb: int, yb: int) -> Any | None:
    """Recorta una caja [min..max] ya ordenada y recortada a la imagen.

    Ordenar con `sorted` evita slices invertidos (alto/ancho negativo) si
    los landmarks llegan en orden inesperado. Devuelve None si la caja
    queda vacia tras recortarla a los limites de la imagen.
    """
    h, w = image.shape[:2]
    x1, x2 = sorted((xa, xb))
    y1, y2 = sorted((ya, yb))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def extract_rois(crop: Any, landmarks: list[Point]) -> RoiRegions:
    """Recorta boca y ambos ojos del crop del chofer usando los landmarks."""
    mouth_l, mouth_r, chin = (
        landmarks[_MOUTH_LEFT],
        landmarks[_MOUTH_RIGHT],
        landmarks[_CHIN],
    )
    right_a, right_b = landmarks[_RIGHT_EYE_A], landmarks[_RIGHT_EYE_B]
    left_a, left_b = landmarks[_LEFT_EYE_A], landmarks[_LEFT_EYE_B]

    return RoiRegions(
        mouth=_crop(crop, mouth_l.x, mouth_l.y, mouth_r.x, chin.y),
        right_eye=_crop(crop, right_a.x, right_a.y, right_b.x, right_b.y),
        left_eye=_crop(crop, left_a.x, left_a.y, left_b.x, left_b.y),
    )
