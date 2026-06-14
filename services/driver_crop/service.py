"""Orquestador del paquete `driver_crop`.

Une deteccion de personas + seleccion por score + recorte + visualizacion.
La salida final de este modulo es:
- `DriverDetection | None` con bbox, conf, score, centro
- la imagen recortada del chofer (numpy array BGR) lista para `driver_state`
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from services.driver_crop.driver_selector import (
    DriverDetection,
    select_driver,
)
from services.driver_crop.person_detector import (
    detect_persons,
    load_model,
)
from services.driver_crop.visualizer import draw_driver, draw_person, draw_status
from services.image_io import load_image, save_image


@dataclass(frozen=True)
class DriverCropResult:
    driver: DriverDetection | None
    crop: Any | None
    frame_width: int
    frame_height: int


def _crop_box(image: Any, box) -> Any:
    """Recorta el bbox del chofer. `box` debe tener x1,y1,x2,y2."""
    h, w = image.shape[:2]
    x1 = max(0, box.x1)
    y1 = max(0, box.y1)
    x2 = min(w, box.x2)
    y2 = min(h, box.y2)
    return image[y1:y2, x1:x2].copy()


def identify_driver_in_frame(
    image: Any,
    model: Any,
    min_confidence: float,
) -> DriverCropResult:
    """Detecta personas y selecciona al chofer en un frame BGR en memoria.

    Pensado para procesamiento de video: el modelo YOLO se carga una vez
    fuera y se reutiliza por cada frame.
    """
    h, w = image.shape[:2]
    persons = detect_persons(model, image, min_confidence)
    driver = select_driver(
        persons=persons,
        image_width=w,
        image_height=h,
        min_confidence=min_confidence,
    )
    crop = _crop_box(image, driver.box) if driver is not None else None
    return DriverCropResult(driver=driver, crop=crop, frame_width=w, frame_height=h)


def identify_driver(
    image_path: Path,
    model_name: str,
    min_confidence: float,
) -> DriverCropResult:
    """Variante path-based: carga la imagen y delega en `identify_driver_in_frame`."""
    model = load_model(model_name)
    image = load_image(image_path)
    return identify_driver_in_frame(image, model, min_confidence)


def render_detection(
    image_path: Path,
    output_path: Path,
    driver: DriverDetection | None,
    persons: list,
) -> Path:
    """Dibuja personas en gris, chofer en verde y guarda la imagen anotada."""
    image = load_image(image_path)

    for person in persons:
        if driver is not None and person.box == driver.box:
            continue
        draw_person(image, person)

    if driver is not None:
        draw_driver(image, driver)

    draw_status(image, driver)
    return save_image(output_path, image)
