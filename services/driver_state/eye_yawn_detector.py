"""Deteccion de ojos cerrados y bostezo con dos modelos YOLO.

Replica la logica del repo `tyrerodr/real-time-drowsy-driving-detection`:

- `detecteye`  clasifica cada ROI de ojo:  {0: "open eye", 1: "close eye"}.
- `detectyawn` clasifica la ROI de boca:   {0: "yawn", 1: "no yawn"}.

De cada inferencia se toma la caja de mayor confianza y se mira su clase.
Sesgo a detectar somnolencia: "close eye" y "yawn" se aceptan con
cualquier confianza, mientras que "open eye" / "no yawn" necesitan superar
un umbral. Si una ROI no produce ninguna caja, se MANTIENE el ultimo estado
conocido (igual que el repo), para tolerar frames sueltos sin deteccion.

El detector es *stateful*: guarda el ultimo estado de cada ojo y de la boca.
Llamar a `reset()` cuando se pierde de vista al chofer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from config.config import EYE_OPEN_MIN_CONFIDENCE, YAWN_NEGATIVE_MIN_CONFIDENCE
from services.driver_state.roi import RoiRegions

# IDs de clase del modelo detecteye: {0: "open eye", 1: "close eye"}.
_EYE_CLASS_OPEN: int = 0
_EYE_CLASS_CLOSE: int = 1
# IDs de clase del modelo detectyawn: {0: "yawn", 1: "no yawn"}.
_YAWN_CLASS_YAWN: int = 0
_YAWN_CLASS_NO_YAWN: int = 1


@dataclass(frozen=True)
class EyeYawnReading:
    """Lectura por frame del estado de ojos y boca del chofer."""

    eyes_closed: bool  # True solo si AMBOS ojos estan cerrados
    left_eye_closed: bool
    right_eye_closed: bool
    eye_confidence: float  # confianza del ojo menos seguro (peor caso)
    yawn: bool
    yawn_confidence: float


@dataclass
class _BinaryState:
    """Ultimo estado conocido de una region (ojo o boca) + su confianza."""

    active: bool = False  # ojo cerrado / boca bostezando
    confidence: float = 0.0


class EyeYawnDetector:
    """Envuelve los dos modelos YOLO y mantiene el estado entre frames."""

    def __init__(
        self,
        eye_model_path: Path,
        yawn_model_path: Path,
        *,
        eye_open_min_confidence: float = EYE_OPEN_MIN_CONFIDENCE,
        yawn_negative_min_confidence: float = YAWN_NEGATIVE_MIN_CONFIDENCE,
    ) -> None:
        self._eye_model = YOLO(str(eye_model_path))
        self._yawn_model = YOLO(str(yawn_model_path))
        self._eye_open_min_confidence = eye_open_min_confidence
        self._yawn_negative_min_confidence = yawn_negative_min_confidence

        self._left_eye = _BinaryState()
        self._right_eye = _BinaryState()
        self._mouth = _BinaryState()

    def reset(self) -> None:
        """Olvida el estado previo (usar cuando se pierde de vista al chofer)."""
        self._left_eye = _BinaryState()
        self._right_eye = _BinaryState()
        self._mouth = _BinaryState()

    def update(self, rois: RoiRegions) -> EyeYawnReading:
        """Corre los modelos sobre las ROIs y devuelve la lectura del frame."""
        self._predict_eye(self._left_eye, rois.left_eye)
        self._predict_eye(self._right_eye, rois.right_eye)
        self._predict_yawn(self._mouth, rois.mouth)

        return EyeYawnReading(
            eyes_closed=self._left_eye.active and self._right_eye.active,
            left_eye_closed=self._left_eye.active,
            right_eye_closed=self._right_eye.active,
            eye_confidence=min(self._left_eye.confidence, self._right_eye.confidence),
            yawn=self._mouth.active,
            yawn_confidence=self._mouth.confidence,
        )

    # --- internos ---

    def _predict_eye(self, state: _BinaryState, roi: Any | None) -> None:
        """Actualiza `state` (cerrado=True) con la prediccion del modelo de ojos."""
        top = self._top_detection(self._eye_model, roi)
        if top is None:
            return  # sin deteccion: conservar el estado previo
        class_id, confidence = top

        if class_id == _EYE_CLASS_CLOSE:
            state.active, state.confidence = True, confidence
        elif class_id == _EYE_CLASS_OPEN and confidence > self._eye_open_min_confidence:
            state.active, state.confidence = False, confidence

    def _predict_yawn(self, state: _BinaryState, roi: Any | None) -> None:
        """Actualiza `state` (bostezo=True) con la prediccion del modelo de boca."""
        top = self._top_detection(self._yawn_model, roi)
        if top is None:
            return  # sin deteccion: conservar el estado previo
        class_id, confidence = top

        if class_id == _YAWN_CLASS_YAWN:
            state.active, state.confidence = True, confidence
        elif (
            class_id == _YAWN_CLASS_NO_YAWN
            and confidence > self._yawn_negative_min_confidence
        ):
            state.active, state.confidence = False, confidence

    @staticmethod
    def _top_detection(model: YOLO, roi: Any | None) -> tuple[int, float] | None:
        """Devuelve (class_id, confianza) de la caja mas fuerte, o None."""
        if roi is None or roi.size == 0:
            return None
        boxes = model.predict(roi, verbose=False)[0].boxes
        if len(boxes) == 0:
            return None
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy()
        best = int(confidences.argmax())
        return int(class_ids[best]), float(confidences[best])
