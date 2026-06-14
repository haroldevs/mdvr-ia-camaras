"""Cliente HTTP para notificar eventos al API externo."""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

from services.location_ws_service import fetch_location

load_dotenv()

_API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8081")
_API_KEY = os.getenv("API_KEY", "")
_TIMEOUT_S = 5

logger = logging.getLogger(__name__)


def notify_event(event_type: str, camera_id: int) -> None:
    """Envia el evento al API externo en un hilo separado (fire-and-forget)."""
    thread = threading.Thread(target=_post_event, args=(event_type, camera_id), daemon=True)
    thread.start()


def _post_event(event_type: str, camera_id: int) -> None:
    lat, lon = fetch_location()
    now = datetime.now(timezone.utc)
    payload = {
        "type": event_type.upper(),
        "occurredAt": now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z",
        "cameraId": camera_id,
        "latitude": lat,
        "longitude": lon,
    }
    headers = {
        "Content-Type": "application/json",
        "X-Api-Key": _API_KEY,
    }
    try:
        response = requests.post(
            f"{_API_BASE_URL}/api/public/events",
            json=payload,
            headers=headers,
            timeout=_TIMEOUT_S,
        )
        if not response.ok:
            logger.warning(
                "API evento rechazado: status=%d body=%s",
                response.status_code,
                response.text[:200],
            )
        else:
            logger.debug("API evento enviado: type=%s camera_id=%d status=%d", event_type, camera_id, response.status_code)
    except requests.RequestException as exc:
        logger.warning("No se pudo notificar evento al API: %s", exc)
