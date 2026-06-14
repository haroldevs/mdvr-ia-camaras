"""Consulta puntual de ubicacion GPS via WebSocket al servidor MDVR.

Abre la conexion, espera el primer mensaje log_bulk con msg_type=Alarm,
extrae lat/lon, cierra el WebSocket y retorna. Si no llega respuesta
antes del timeout, retorna (0.0, 0.0).
"""

from __future__ import annotations

import json
import logging
import os
import threading

import websocket
from dotenv import load_dotenv

load_dotenv()

_WS_URL = os.getenv("LOCATION_WS_URL", "ws://18.206.162.10:8001/ws?password=logdy_dev_2026")
_DEFAULT_TIMEOUT_S: float = 10.0

logger = logging.getLogger(__name__)


def fetch_location(timeout_s: float = _DEFAULT_TIMEOUT_S) -> tuple[float, float]:
    """Abre el WebSocket, espera el primer Alarm con ubicacion y cierra la conexion.

    Returns:
        (lat, lon) en grados decimales. Puede ser (0.0, 0.0) si el dispositivo
        aun no tiene fix GPS o si se agota el timeout.
    """
    result: list[tuple[float, float]] = []
    done = threading.Event()

    def on_message(ws: websocket.WebSocketApp, raw: str) -> None:
        if done.is_set():
            return
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return

        if data.get("message_type") != "log_bulk":
            return

        for log in data.get("messages", []):
            content: str = log.get("content", "")
            if "msg_type=Alarm" not in content:
                continue

            payload_start = content.find("payload=")
            if payload_start == -1:
                continue

            payload_str = content[payload_start + 8:]
            device_id_end = payload_str.find(" device_id=")
            json_str = payload_str[:device_id_end] if device_id_end != -1 else payload_str

            try:
                payload = json.loads(json_str)
                lat = payload.get("lat", 0) / 1_000_000
                lon = payload.get("lon", 0) / 1_000_000
                result.append((lat, lon))
                logger.debug("Ubicacion obtenida: lat=%.6f lon=%.6f", lat, lon)
            except (json.JSONDecodeError, TypeError, ZeroDivisionError):
                logger.debug("No se pudo parsear payload de alarma: %.100s", json_str)

            # Cerrar tras el primer Alarm, haya coordenadas validas o no.
            done.set()
            ws.close()
            return

    def on_error(ws: websocket.WebSocketApp, error: Exception) -> None:
        logger.warning("LocationWS error: %s", error)
        done.set()

    def on_open(ws: websocket.WebSocketApp) -> None:
        logger.debug("LocationWS conectado")

    def on_close(ws: websocket.WebSocketApp, code: int | None, msg: str | None) -> None:
        logger.debug("LocationWS cerrado code=%s", code)
        done.set()

    ws_app = websocket.WebSocketApp(
        _WS_URL,
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close,
    )

    thread = threading.Thread(target=ws_app.run_forever, daemon=True, name="location-ws-query")
    thread.start()

    timed_out = not done.wait(timeout=timeout_s)
    if timed_out:
        logger.warning("LocationWS timeout (%.1fs), cerrando conexion", timeout_s)
        ws_app.close()

    thread.join(timeout=2.0)

    return result[0] if result else (0.0, 0.0)
