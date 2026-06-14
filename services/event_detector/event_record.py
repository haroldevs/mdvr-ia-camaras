"""Estructura de evento detectado en el video.

Tres tipos de evento de alto nivel, alineados con lo que pidio el negocio:
- `phone_use`   uso de celular
- `closed_eyes` ojos cerrados de forma sostenida (microsueno)
- `yawn`        bostezo
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# Tipos de evento de alto nivel.
PHONE_EVENT_TYPE: str = "phone_use"
CLOSED_EYES_EVENT_TYPE: str = "closed_eyes"
YAWN_EVENT_TYPE: str = "yawn"

# Sub-tipos descriptivos.
PHONE_SUBTYPE: str = "phone"
CLOSED_EYES_SUBTYPE: str = "microsleep"
YAWN_SUBTYPE: str = "yawn"


@dataclass(frozen=True)
class EventRecord:
    """Un evento confirmado por algun detector."""

    type: str
    subtype: str
    timestamp_s: float
    frame_index: int
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
