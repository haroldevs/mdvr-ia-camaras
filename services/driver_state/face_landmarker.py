"""Deteccion de landmarks faciales con MediaPipe Tasks API (FaceLandmarker).

MediaPipe >= 0.10.21 removio la API legacy `mp.solutions.face_mesh`. Usamos
`mp.tasks.vision.FaceLandmarker`, que es la API recomendada actualmente y
necesita un archivo de modelo `.task` en disco (ver config.FACE_LANDMARKER_MODEL).

Devuelve los 468+ landmarks del rostro en pixeles. Otros modulos
(`roi`) toman de ahi los puntos que recortan ojos y boca.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import cv2
import mediapipe as mp

from config.config import FACE_LANDMARKER_MODEL


class Point(NamedTuple):
    """Landmark facial en coordenadas de pixel sobre la imagen analizada."""

    x: int
    y: int


_BaseOptions = mp.tasks.BaseOptions
_FaceLandmarker = mp.tasks.vision.FaceLandmarker
_FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
_VisionRunningMode = mp.tasks.vision.RunningMode
_MPImage = mp.Image
_MPImageFormat = mp.ImageFormat


class FaceMeshDetector:
    """Wrapper de MediaPipe FaceLandmarker para imagenes estaticas (un rostro)."""

    def __init__(
        self,
        model_path: Path = FACE_LANDMARKER_MODEL,
        min_detection_confidence: float = 0.5,
    ) -> None:
        options = _FaceLandmarkerOptions(
            base_options=_BaseOptions(model_asset_path=str(model_path)),
            running_mode=_VisionRunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )
        self._landmarker = _FaceLandmarker.create_from_options(options)

    def detect(self, image_bgr: cv2.typing.MatLike) -> list[Point] | None:
        """Devuelve los landmarks (x,y en pixeles) del primer rostro, o None."""
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = _MPImage(image_format=_MPImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]
        return [Point(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    def close(self) -> None:
        self._landmarker.close()
