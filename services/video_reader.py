"""Lector de video con muestreo a FPS objetivo.

Decodificar cada frame es caro. Usamos `grab() + retrieve()` para
saltar frames sin pagar el costo del decode: `grab()` solo avanza
internamente, `retrieve()` solo decodifica los frames que vamos a
usar.

Referencia: para 1920x1080, `grab()` ~2.5ms vs `read()` ~12ms.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import cv2

DEFAULT_FPS_FALLBACK: float = 30.0


@dataclass(frozen=True)
class VideoFrame:
    """Frame muestreado del video con su posicion temporal."""

    index: int  # indice del frame muestreado (0, 1, 2, ...)
    timestamp_s: float  # tiempo del video en segundos
    image: Any  # ndarray BGR


def iter_video_frames(video_path: Path, target_fps: float) -> Iterator[VideoFrame]:
    """Itera el video emitiendo un frame por cada `1/target_fps` segundos.

    Yields:
        VideoFrame con la imagen ya decodificada lista para procesar.

    Raises:
        ValueError si `target_fps` no es positivo.
        RuntimeError si OpenCV no puede abrir el video.
    """
    if target_fps <= 0:
        raise ValueError(f"target_fps debe ser > 0, recibido {target_fps}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"No pude abrir el video: {video_path}")

    try:
        yield from _iterate(capture, target_fps)
    finally:
        capture.release()


def _iterate(capture: cv2.VideoCapture, target_fps: float) -> Iterator[VideoFrame]:
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    if source_fps <= 0:
        source_fps = DEFAULT_FPS_FALLBACK

    sample_interval_s = 1.0 / target_fps
    next_sample_s = 0.0
    sampled_index = 0
    raw_frame_idx = 0

    while True:
        grabbed = capture.grab()
        if not grabbed:
            return

        current_s = raw_frame_idx / source_fps
        raw_frame_idx += 1

        if current_s + 1e-6 < next_sample_s:
            continue

        retrieved, frame = capture.retrieve()
        if not retrieved or frame is None:
            return

        yield VideoFrame(index=sampled_index, timestamp_s=current_s, image=frame)
        sampled_index += 1
        next_sample_s += sample_interval_s
