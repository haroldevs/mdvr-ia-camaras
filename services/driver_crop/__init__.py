"""Paquete `driver_crop`: localiza al chofer y recorta su region."""

from services.driver_crop.driver_selector import (
    DriverDetection,
    DriverScoringWeights,
    select_driver,
)
from services.driver_crop.person_detector import (
    BoundingBox,
    PersonDetection,
    detect_persons,
    load_model,
)
from services.driver_crop.service import (
    DriverCropResult,
    identify_driver,
    identify_driver_in_frame,
)
from services.driver_crop.visualizer import draw_driver, draw_person, draw_status

__all__ = [
    "BoundingBox",
    "DriverCropResult",
    "DriverDetection",
    "DriverScoringWeights",
    "PersonDetection",
    "detect_persons",
    "draw_driver",
    "draw_person",
    "draw_status",
    "identify_driver",
    "identify_driver_in_frame",
    "load_model",
    "select_driver",
]
