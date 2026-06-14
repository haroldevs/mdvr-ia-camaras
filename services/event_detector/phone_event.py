"""Detector de evento de uso de celular.

Por frame, mira el resultado del estado del chofer. Si hay celular
detectado, emite un `EventRecord` candidato. El cooldown se aplica
fuera (en el pipeline).
"""

from __future__ import annotations

from services.driver_state.result import DriverStateResult
from services.event_detector.event_record import (
    PHONE_EVENT_TYPE,
    PHONE_SUBTYPE,
    EventRecord,
)


class PhoneEventDetector:
    """Detector stateless de uso de celular por frame."""

    def evaluate(
        self,
        result: DriverStateResult,
        timestamp_s: float,
        frame_index: int,
    ) -> EventRecord | None:
        if not result.phone_detected:
            return None
        return EventRecord(
            type=PHONE_EVENT_TYPE,
            subtype=PHONE_SUBTYPE,
            timestamp_s=timestamp_s,
            frame_index=frame_index,
            details={"phone_confidence": round(result.phone_confidence, 3)},
        )
