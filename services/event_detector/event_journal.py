"""Journal de eventos: persiste cada evento en un unico JSON por video.

Cada `append` reescribe el archivo. Es escritura incremental para que,
si el proceso muere a la mitad, los eventos confirmados queden en disco.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from services.event_api_client import notify_event
from services.event_detector.event_record import EventRecord


class EventJournal:
    """Acumula eventos en memoria y los persiste como JSON unico."""

    def __init__(self, video_name: str, output_path: Path, camera_id: int = 0) -> None:
        self._video_name = video_name
        self._output_path = output_path
        self._camera_id = camera_id
        self._events: list[EventRecord] = []
        self._flush()

    def append(self, event: EventRecord) -> None:
        self._events.append(event)
        self._flush()
        notify_event(event.type, self._camera_id)

    @property
    def events(self) -> list[EventRecord]:
        return list(self._events)

    def _flush(self) -> None:
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "video": self._video_name,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event_count": len(self._events),
            "events": [event.to_dict() for event in self._events],
        }
        with self._output_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
