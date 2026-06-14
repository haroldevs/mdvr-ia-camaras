"""Visualizacion de las detecciones y la seleccion del chofer."""

from __future__ import annotations

from typing import Any

import cv2

from services.driver_crop.driver_selector import DriverDetection
from services.driver_crop.person_detector import PersonDetection


GRAY_COLOR: tuple[int, int, int] = (120, 120, 120)
GREEN_COLOR: tuple[int, int, int] = (0, 255, 0)
RED_COLOR: tuple[int, int, int] = (0, 0, 255)


def _draw_rectangle(
    image: Any,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)


def _draw_label(
    image: Any,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    scale: float = 0.7,
    thickness: int = 2,
) -> None:
    cv2.putText(
        image,
        text,
        (x, max(y, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
    )


def draw_person(image: Any, person: PersonDetection) -> None:
    """Dibuja una persona no-chofer en gris."""
    box = person.box
    _draw_rectangle(image, box.x1, box.y1, box.x2, box.y2, GRAY_COLOR)
    _draw_label(
        image,
        f"person {person.confidence:.2f}",
        box.x1,
        box.y1 - 10,
        GRAY_COLOR,
    )


def draw_driver(image: Any, driver: DriverDetection) -> None:
    """Dibuja bbox verde, centro y etiqueta DRIVER con score."""
    box = driver.box
    _draw_rectangle(image, box.x1, box.y1, box.x2, box.y2, GREEN_COLOR, thickness=3)

    cv2.circle(image, driver.center, 6, GREEN_COLOR, -1)
    cv2.line(
        image, (driver.center_x, 0), (driver.center_x, image.shape[0]), GREEN_COLOR, 1
    )
    cv2.line(
        image, (0, driver.center_y), (image.shape[1], driver.center_y), GREEN_COLOR, 1
    )

    _draw_label(
        image,
        f"DRIVER score={driver.score:.2f} conf={driver.confidence:.2f}",
        box.x1,
        box.y1 - 10,
        GREEN_COLOR,
        scale=0.8,
    )


def draw_status(image: Any, driver: DriverDetection | None) -> None:
    """Banda superior con el estado final."""
    if driver is None:
        text, color = "NO DRIVER DETECTED", RED_COLOR
    else:
        text = f"DRIVER DETECTED (score={driver.score:.2f})"
        color = GREEN_COLOR

    _draw_label(
        image,
        text,
        30,
        50,
        color,
        scale=1.2,
        thickness=3,
    )
