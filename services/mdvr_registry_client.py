"""Cliente para descubrir unidades MDVR y resolver sus URLs HLS."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import requests

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_S = 10


@dataclass(frozen=True)
class CameraStream:
    camera_id: int
    channel: int
    camera_name: str
    serial_number: str
    vehicle_plate: str
    hls_url: str
    stream_name: str


def discover_streams(
    registry_url: str,
    api_key: str,
    mdvr_base_url: str,
    channel: int = 1,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> list[CameraStream]:
    """Descubre todas las camaras activas del canal indicado y devuelve sus streams HLS.

    Por cada unidad de grabacion en el registry:
      1. Busca la camara del canal `channel`.
      2. Llama al endpoint /ready del servidor MDVR con el serial de la unidad.
      3. Si el stream existe y el manifest esta disponible, construye la URL HLS.
    """
    units = _fetch_recording_units(registry_url, api_key, timeout_s)
    streams: list[CameraStream] = []

    for unit in units:
        serial = unit.get("serialNumber", "")
        plate = unit.get("vehiclePlate", "")
        cameras: list[dict] = unit.get("cameras", [])

        target_camera = next((c for c in cameras if c.get("channel") == channel), None)
        if target_camera is None:
            logger.warning(
                "Unidad %s (%s) no tiene camara en canal %d — saltando",
                serial,
                plate,
                channel,
            )
            continue

        camera_id: int = target_camera["id"]
        camera_name: str = target_camera.get("name", f"ch{channel}")

        ready = _fetch_ready(mdvr_base_url, serial, channel, timeout_s)
        if ready is None:
            continue

        if not ready.get("ok") or not ready.get("manifest_exists"):
            logger.warning(
                "MDVR %s canal %d no esta listo (ok=%s manifest_exists=%s)",
                serial,
                channel,
                ready.get("ok"),
                ready.get("manifest_exists"),
            )
            continue

        manifest_url: str = ready["manifest_url"]
        hls_url = mdvr_base_url.rstrip("/") + manifest_url

        stream_name = f"{serial}_ch{channel}"

        streams.append(
            CameraStream(
                camera_id=camera_id,
                channel=channel,
                camera_name=camera_name,
                serial_number=serial,
                vehicle_plate=plate,
                hls_url=hls_url,
                stream_name=stream_name,
            )
        )
        logger.info(
            "Camara descubierta: id=%d serial=%s canal=%d url=%s",
            camera_id,
            serial,
            channel,
            hls_url,
        )

    return streams


def _fetch_recording_units(
    registry_url: str,
    api_key: str,
    timeout_s: float,
) -> list[dict]:
    try:
        resp = requests.get(
            registry_url,
            headers={"X-Api-Key": api_key},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not payload.get("success"):
            logger.error("Registry respondio success=false: %s", payload.get("message"))
            return []
        return payload.get("data", [])
    except requests.RequestException as exc:
        logger.error("Error consultando registry %s: %s", registry_url, exc)
        return []


def _fetch_ready(
    mdvr_base_url: str,
    serial: str,
    channel: int,
    timeout_s: float,
) -> dict | None:
    url = f"{mdvr_base_url.rstrip('/')}/ready"
    try:
        resp = requests.get(
            url,
            params={"device_id": serial, "channel": channel},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as exc:
        logger.error("Error consultando /ready para serial=%s canal=%d: %s", serial, channel, exc)
        return None
