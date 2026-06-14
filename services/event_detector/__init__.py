"""Paquete `event_detector`: detecta eventos a partir del estado por frame.

- `event_record`: dataclass de evento + constantes de tipo/subtipo.
- `cooldown`: bloquea repeticiones de un mismo tipo de evento.
- `event_journal`: persistencia en JSON unico por video.
- `phone_event`: detector de uso de celular (stateless).
- `sustained_event`: detector generico de patron sostenido (ojos/bostezo).
- `pipeline`: orquestador del procesamiento de un video completo.
"""

from services.event_detector.cooldown import CooldownTracker
from services.event_detector.event_journal import EventJournal
from services.event_detector.event_record import (
    CLOSED_EYES_EVENT_TYPE,
    CLOSED_EYES_SUBTYPE,
    PHONE_EVENT_TYPE,
    PHONE_SUBTYPE,
    YAWN_EVENT_TYPE,
    YAWN_SUBTYPE,
    EventRecord,
)
from services.event_detector.phone_event import PhoneEventDetector
from services.event_detector.sustained_event import (
    SustainedEventConfig,
    SustainedEventDetector,
)

__all__ = [
    "CLOSED_EYES_EVENT_TYPE",
    "CLOSED_EYES_SUBTYPE",
    "CooldownTracker",
    "EventJournal",
    "EventRecord",
    "PHONE_EVENT_TYPE",
    "PHONE_SUBTYPE",
    "PhoneEventDetector",
    "SustainedEventConfig",
    "SustainedEventDetector",
    "YAWN_EVENT_TYPE",
    "YAWN_SUBTYPE",
]
