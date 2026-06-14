"""CLI para monitorear un stream HLS y persistir eventos en JSON."""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")

from services.hls_event_service import HLSEventService, StreamProcessResult


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ia_hls",
        description="Procesa un stream HLS en tiempo real y guarda eventos en JSON.",
    )
    parser.add_argument("source_url", help="URL HLS a monitorear.")
    parser.add_argument(
        "--camera-id",
        type=int,
        required=True,
        help="ID de camara a reportar en el API de eventos.",
    )
    parser.add_argument(
        "--stream-name",
        default=None,
        help="Nombre base de salida para JSON/logs. Por defecto se deriva de la URL.",
    )
    parser.add_argument(
        "--max-runtime-s",
        type=float,
        default=None,
        help="Detiene el servicio tras N segundos. Util para pruebas.",
    )
    parser.add_argument(
        "--reconnect-delay-s",
        type=float,
        default=3.0,
        help="Segundos de espera entre reintentos cuando el stream cae.",
    )
    return parser.parse_args(argv)


def _print_summary(result: StreamProcessResult) -> None:
    print(f"Stream procesado:   {result.source_url}")
    print(f"Nombre salida:      {result.stream_name}")
    print(f"Frames muestreados: {result.sampled_frames}")
    print(f"Eventos detectados: {result.total_events}")
    print(f"Reconexiones:       {result.reconnect_count}")
    print(f"Eventos JSON:       {result.events_path}")
    print(f"Logs:               {result.log_path}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    service = HLSEventService(
        source_url=args.source_url,
        stream_name=args.stream_name,
        reconnect_delay_s=args.reconnect_delay_s,
        camera_id=args.camera_id,
    )

    try:
        result = service.run(max_runtime_s=args.max_runtime_s)
    except Exception as err:
        print(f"Error procesando stream HLS: {err}", file=sys.stderr)
        return 1

    _print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
