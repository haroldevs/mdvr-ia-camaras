"""Orquestador MDVR: descubre camaras via API y lanza un worker HLS por cada una."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time

from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

from services.hls_event_service import HLSEventService  # noqa: E402
from services.mdvr_registry_client import CameraStream, discover_streams  # noqa: E402

_API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8081")
_API_KEY = os.getenv("API_KEY", "geo-mdvr-2026")
_MDVR_BASE_URL = os.getenv("MDVR_BASE_URL", "http://3.238.106.5:8080")
_REDISCOVER_INTERVAL_S = float(os.getenv("MDVR_REDISCOVER_INTERVAL_S", "60"))
# TEST: stream fijo para pruebas; quitar cuando se use discovery dinamico
_TEST_STREAM_URL = os.getenv("TEST_STREAM_URL")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger("ia_mdvr")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ia_mdvr",
        description="Descubre todas las camaras MDVR y monitorea sus streams HLS.",
    )
    parser.add_argument(
        "--registry-url",
        default=_API_BASE_URL + "/api/public/recording-units",
        help="URL del endpoint de recording-units.",
    )
    parser.add_argument(
        "--api-key",
        default=_API_KEY,
        help="API key para el registry.",
    )
    parser.add_argument(
        "--mdvr-base-url",
        default=_MDVR_BASE_URL,
        help="URL base del servidor MDVR (sin ruta).",
    )
    parser.add_argument(
        "--channel",
        type=int,
        default=1,
        help="Canal a monitorear (default: 1).",
    )
    parser.add_argument(
        "--reconnect-delay-s",
        type=float,
        default=3.0,
        help="Segundos entre reintentos de reconexion HLS.",
    )
    parser.add_argument(
        "--max-runtime-s",
        type=float,
        default=None,
        help="Tiempo maximo de ejecucion en segundos. Util para pruebas.",
    )
    return parser.parse_args(argv)


def _worker(
    stream: CameraStream, reconnect_delay_s: float, max_runtime_s: float | None
) -> None:
    logger.info(
        "Iniciando worker: serial=%s camara_id=%d url=%s",
        stream.serial_number,
        stream.camera_id,
        stream.hls_url,
    )
    service = HLSEventService(
        source_url=stream.hls_url,
        stream_name=stream.stream_name,
        reconnect_delay_s=reconnect_delay_s,
        camera_id=stream.camera_id,
    )
    try:
        result = service.run(max_runtime_s=max_runtime_s)
        logger.info(
            "Worker finalizado: serial=%s frames=%d eventos=%d reconexiones=%d",
            stream.serial_number,
            result.sampled_frames,
            result.total_events,
            result.reconnect_count,
        )
    except Exception:
        logger.exception("Worker terminado con error: serial=%s", stream.serial_number)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    logger.info("Descubriendo camaras desde %s ...", args.registry_url)
    streams = discover_streams(
        registry_url=args.registry_url,
        api_key=args.api_key,
        mdvr_base_url=args.mdvr_base_url,
        channel=args.channel,
    )

    if _TEST_STREAM_URL:
        logger.info("MODO PRUEBA: sobreescribiendo hls_url con %s", _TEST_STREAM_URL)
        streams = [
            CameraStream(
                camera_id=s.camera_id,
                channel=s.channel,
                camera_name=s.camera_name,
                serial_number=s.serial_number,
                vehicle_plate=s.vehicle_plate,
                hls_url=_TEST_STREAM_URL,
                stream_name=s.stream_name,
            )
            for s in streams
        ]

    if not streams:
        logger.error("No se encontraron streams activos. Abortando.")
        return 1

    logger.info("%d stream(s) activo(s) encontrado(s).", len(streams))

    # Clave: stream_name → thread activo
    active_workers: dict[str, threading.Thread] = {}

    def _launch_stream(stream: CameraStream) -> None:
        t = threading.Thread(
            target=_worker,
            args=(stream, args.reconnect_delay_s, args.max_runtime_s),
            name=f"worker-{stream.stream_name}",
            daemon=True,
        )
        active_workers[stream.stream_name] = t
        t.start()

    for stream in streams:
        _launch_stream(stream)

    started_at = time.monotonic()

    try:
        while True:
            # Comprueba si se supero el tiempo maximo
            if args.max_runtime_s is not None:
                elapsed = time.monotonic() - started_at
                if elapsed >= args.max_runtime_s:
                    break

            time.sleep(_REDISCOVER_INTERVAL_S)

            current_streams = discover_streams(
                registry_url=args.registry_url,
                api_key=args.api_key,
                mdvr_base_url=args.mdvr_base_url,
                channel=args.channel,
            )
            if _TEST_STREAM_URL:
                current_streams = [
                    CameraStream(
                        camera_id=s.camera_id,
                        channel=s.channel,
                        camera_name=s.camera_name,
                        serial_number=s.serial_number,
                        vehicle_plate=s.vehicle_plate,
                        hls_url=_TEST_STREAM_URL,
                        stream_name=s.stream_name,
                    )
                    for s in current_streams
                ]
            for stream in current_streams:
                existing = active_workers.get(stream.stream_name)
                if existing is None or not existing.is_alive():
                    logger.info(
                        "Lanzando worker nuevo/reiniciado para %s", stream.stream_name
                    )
                    _launch_stream(stream)

    except KeyboardInterrupt:
        logger.info("Interrupcion recibida. Esperando que los workers terminen...")

    # Esperar a que todos los workers terminen
    for name, t in active_workers.items():
        if t.is_alive():
            logger.info("Esperando worker: %s", name)
            t.join(timeout=10)

    logger.info("Todos los workers finalizados.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
