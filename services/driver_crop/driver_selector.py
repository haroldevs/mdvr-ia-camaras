"""Seleccion dinamica del chofer entre todas las personas detectadas.

Idea: el chofer es la persona con mayor score combinando:
- confianza de YOLO
- que tan a la derecha del frame esta su centro
- que tan grande es su bounding box relativa al frame

No se usa una zona rigida tipo "x > 55%" para soportar variaciones
de camara (mas cerca, mas lejos, otro angulo).
"""

from __future__ import annotations

from dataclasses import dataclass

from services.driver_crop.person_detector import BoundingBox, PersonDetection


@dataclass(frozen=True)
class DriverScoringWeights:
    """Pesos del score final. Deben sumar 1.0."""

    confidence: float = 0.40
    right_position: float = 0.40
    area: float = 0.20

    def __post_init__(self) -> None:
        total = self.confidence + self.right_position + self.area
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Los pesos del score deben sumar 1.0, suman {total:.3f}")


@dataclass(frozen=True)
class DriverDetection:
    """Resultado de la seleccion del chofer."""

    confidence: float
    box: BoundingBox
    score: float
    center_x: int
    center_y: int

    @property
    def center(self) -> tuple[int, int]:
        return self.center_x, self.center_y


def _right_position_score(person: PersonDetection, image_width: int) -> float:
    """Que tan a la derecha esta el centro. Rango [0, 1]."""
    if image_width <= 0:
        return 0.0
    center_x, _ = person.center
    return max(0.0, min(1.0, center_x / image_width))


def _area_score(person: PersonDetection, image_area: int) -> float:
    """Tamano relativo del bbox. Rango [0, 1]."""
    if image_area <= 0:
        return 0.0
    return max(0.0, min(1.0, person.box.area / image_area))


def _compute_score(
    person: PersonDetection,
    image_width: int,
    image_height: int,
    weights: DriverScoringWeights,
) -> float:
    confidence = person.confidence
    right_score = _right_position_score(person, image_width)
    area_score = _area_score(person, image_width * image_height)

    return (
        confidence * weights.confidence
        + right_score * weights.right_position
        + area_score * weights.area
    )


def select_driver(
    persons: list[PersonDetection],
    image_width: int,
    image_height: int,
    min_confidence: float,
    weights: DriverScoringWeights = DriverScoringWeights(),
) -> DriverDetection | None:
    """Elige al chofer como la persona con mayor score.

    Devuelve `None` si no hay candidatos validos.
    """
    best: DriverDetection | None = None

    for person in persons:
        if person.confidence < min_confidence:
            continue

        score = _compute_score(person, image_width, image_height, weights)
        center_x, center_y = person.center

        candidate = DriverDetection(
            confidence=person.confidence,
            box=person.box,
            score=score,
            center_x=center_x,
            center_y=center_y,
        )

        if best is None or candidate.score > best.score:
            best = candidate

    return best
