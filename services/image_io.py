"""Utilidades de carga y guardado de imagen."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2


def load_image(image_path: Path) -> Any:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"No pude leer la imagen: {image_path}")
    return image


def save_image(output_path: Path, image: Any) -> Path:
    saved = cv2.imwrite(str(output_path), image)
    if not saved:
        raise RuntimeError(f"No pude guardar la imagen en: {output_path}")
    return output_path
