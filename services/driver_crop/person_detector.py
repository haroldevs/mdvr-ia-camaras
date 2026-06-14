"""Deteccion cruda de personas usando YOLO.

Convierte la salida cruda de Ultralytics en una lista de `PersonDetection`,
filtrando solo la clase "person" con confianza suficiente.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple

from ultralytics import YOLO


PERSON_LABEL = "person"


class BoundingBox(NamedTuple):
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[int, int]:
        return (self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2


class PersonDetection(NamedTuple):
    confidence: float
    box: BoundingBox

    @property
    def center(self) -> tuple[int, int]:
        return self.box.center


def load_model(model_name: str) -> YOLO:
    return YOLO(model_name)


def _as_yolo_source(image: Any) -> Any:
    """YOLO acepta str de path o ndarray BGR. Si llega `Path`, convierte a str."""
    if isinstance(image, Path):
        return str(image)
    return image


def run_yolo_inference(model: YOLO, image: Any) -> Any:
    """Corre YOLO sobre un frame ndarray BGR o ruta y devuelve el primer `Results`."""
    return model(_as_yolo_source(image), verbose=False)[0]


def parse_person(
    raw_box: Any, model: YOLO, min_confidence: float
) -> PersonDetection | None:
    """Convierte una deteccion cruda a `PersonDetection` si es persona valida."""
    class_id = int(raw_box.cls[0])
    label = str(model.names[class_id])

    if label != PERSON_LABEL:
        return None

    confidence = float(raw_box.conf[0])
    if confidence < min_confidence:
        return None

    x1, y1, x2, y2 = (int(v) for v in raw_box.xyxy[0])
    return PersonDetection(confidence=confidence, box=BoundingBox(x1, y1, x2, y2))


def detect_persons(
    model: YOLO,
    image: Any,
    min_confidence: float,
) -> list[PersonDetection]:
    """Devuelve personas detectadas. `image` puede ser un ndarray BGR o un path."""
    results = run_yolo_inference(model, image)

    persons: list[PersonDetection] = []
    for raw_box in results.boxes:
        person = parse_person(raw_box, model, min_confidence)
        if person is not None:
            persons.append(person)

    return persons
