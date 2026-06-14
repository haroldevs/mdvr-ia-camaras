"""Punto de entrada del pipeline de IA.

Recibe la ruta de un video y detecta:
- uso de celular
- fatiga (bostezo, cierre prolongado de ojos, PERCLOS)

Genera por video:
- `processed/events/<video>.json` con la lista de eventos
- `processed/logs/<video>.log`    con los logs (NO en consola)

Uso:
    uv run ia.py <ruta_al_video>

Ejemplos:
    uv run ia.py assets/cansancio.mp4
    uv run ia.py assets/uso-celular.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from ia_test import ANNOTATED_DIR, _annotate_video, _load_events

from services.event_detector.pipeline import ProcessVideoResult, process_video


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ia",
        description="Procesa un video y guarda los eventos detectados en JSON.",
    )
    parser.add_argument(
        "video_path",
        type=Path,
        help="Ruta al archivo de video (mp4) a procesar.",
    )
    return parser.parse_args(argv)


def _print_summary(result: ProcessVideoResult) -> None:
    print(f"Video procesado:    {result.video_path}")
    print(f"Frames muestreados: {result.sampled_frames}")
    print(f"Eventos detectados: {result.total_events}")
    print(f"Eventos JSON:       {result.events_path}")
    print(f"Logs:               {result.log_path}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    try:
        result = process_video(args.video_path)
    except FileNotFoundError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2
    except Exception as err:  # fallback final: el pipeline ya logueo el detalle
        print(f"Error procesando video: {err}", file=sys.stderr)
        return 1

    out_path = ANNOTATED_DIR / f"{result.video_path.stem}_annotated.mp4"
    print(f"\nGenerando video anotado: {out_path}")
    _annotate_video(result.video_path, _load_events(result.events_path), out_path)
    print(f"Video anotado guardado en: {out_path}")

    _print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
