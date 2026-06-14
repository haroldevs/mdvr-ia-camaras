"""Genera un video anotado a partir de un video y su JSON de eventos.

Lee el JSON generado por `ia.py` y produce un nuevo video donde cada
frame muestra:
- Timestamp actual en la esquina superior izquierda
- Banner de alerta cuando hay un evento activo (dura `EVENT_DISPLAY_S` seg)
- Marcador de pulso breve en el instante exacto del evento

Uso:
    uv run ia_test.py <ruta_al_video>
    uv run ia_test.py assets/cansancio.mp4
    uv run ia_test.py assets/uso-celular.mp4

Salida:
    processed/annotated/<video_stem>_annotated.mp4
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

EVENTS_DIR = Path("processed/events")
ANNOTATED_DIR = Path("processed/annotated")

# Cuántos segundos permanece visible el banner tras el instante del evento
EVENT_DISPLAY_S: float = 3.0
# Cuántos segundos dura el pulso de destello en el instante del evento
PULSE_DISPLAY_S: float = 0.4

# Colores BGR
COLOR_PHONE = (0, 80, 255)      # rojo-naranja
COLOR_FATIGUE = (0, 165, 255)   # naranja
COLOR_PULSE = (255, 255, 255)   # blanco brillante
COLOR_BG_DARK = (20, 20, 20)
COLOR_TEXT = (255, 255, 255)
COLOR_TS = (200, 200, 200)

LABEL_MAP = {
    "phone_use": "USO DE CELULAR",
    "fatigue":   "FATIGA / SOMNOLENCIA",
}


def _load_events(events_path: Path) -> list[dict]:
    with events_path.open(encoding="utf-8") as f:
        data = json.load(f)
    return data.get("events", [])


def _event_color(event_type: str) -> tuple[int, int, int]:
    return COLOR_PHONE if event_type == "phone_use" else COLOR_FATIGUE


def _active_events(events: list[dict], ts: float) -> list[dict]:
    """Devuelve eventos cuyo banner debe mostrarse en el timestamp `ts`."""
    return [
        e for e in events
        if e["timestamp_s"] <= ts < e["timestamp_s"] + EVENT_DISPLAY_S
    ]


def _pulse_events(events: list[dict], ts: float) -> list[dict]:
    """Devuelve eventos en su instante de pulso (destello inmediato)."""
    return [
        e for e in events
        if e["timestamp_s"] <= ts < e["timestamp_s"] + PULSE_DISPLAY_S
    ]


def _draw_timestamp(frame: np.ndarray, ts: float) -> None:
    mins = int(ts) // 60
    secs = ts % 60
    text = f"{mins:02d}:{secs:06.3f}"
    cv2.putText(
        frame, text, (12, 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3, cv2.LINE_AA,
    )
    cv2.putText(
        frame, text, (12, 32),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_TS, 1, cv2.LINE_AA,
    )


def _draw_event_banner(frame: np.ndarray, event: dict, slot: int) -> None:
    """Dibuja un banner de evento en la posición vertical `slot`."""
    h, w = frame.shape[:2]
    color = _event_color(event["type"])
    label = LABEL_MAP.get(event["type"], event["type"].upper())
    subtype = event.get("subtype", "")
    details = event.get("details", {})

    banner_h = 56
    # Banners apilados desde arriba, debajo del timestamp (≈48 px)
    y_top = 48 + slot * (banner_h + 6)
    y_bot = y_top + banner_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y_top), (w, y_bot), COLOR_BG_DARK, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    cv2.rectangle(frame, (0, y_top), (8, y_bot), color, -1)

    ts_evt = event["timestamp_s"]
    detail_str = "  ".join(f"{k}={v}" for k, v in details.items())
    line1 = f"[{label}]  subtype={subtype}  @ {ts_evt:.2f}s"
    line2 = detail_str if detail_str else ""

    cv2.putText(
        frame, line1, (16, y_top + 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA,
    )
    if line2:
        cv2.putText(
            frame, line2, (16, y_top + 44),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_TEXT, 1, cv2.LINE_AA,
        )


def _draw_pulse(frame: np.ndarray, event: dict) -> None:
    """Destello de borde de color en el instante del evento."""
    color = _event_color(event["type"])
    h, w = frame.shape[:2]
    thickness = 8
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, thickness)


# Mapa de rotación de metadatos → constante OpenCV
_ROTATION_MAP = {
    90:  cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def _annotate_video(video_path: Path, events: list[dict], out_path: Path) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No pude abrir el video: {video_path}")

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w_raw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_raw = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Rotación almacenada en metadatos (0 / 90 / 180 / 270)
    rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META))
    # Si el video está girado 90/270° las dimensiones de salida se invierten
    out_w = h_raw if rotation in (90, 270) else w_raw
    out_h = w_raw if rotation in (90, 270) else h_raw

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Si ffmpeg disponible: escribir mp4v temporal y re-codificar a H.264 con faststart.
    # Si no: escribir mp4v directo (menos compatible con browsers).
    ffmpeg_bin = shutil.which("ffmpeg")
    tmp_path   = out_path.with_suffix(".tmp.mp4") if ffmpeg_bin else None
    write_path = tmp_path or out_path

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(write_path), fourcc, fps, (out_w, out_h))

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Aplicar rotación antes de anotar para que los banners queden en la posición correcta
            if rotation in _ROTATION_MAP:
                frame = cv2.rotate(frame, _ROTATION_MAP[rotation])

            ts = frame_idx / fps

            pulse = _pulse_events(events, ts)
            for evt in pulse:
                _draw_pulse(frame, evt)

            active = _active_events(events, ts)
            for slot, evt in enumerate(active):
                _draw_event_banner(frame, evt, slot)

            _draw_timestamp(frame, ts)

            writer.write(frame)
            frame_idx += 1

            if frame_idx % 100 == 0:
                pct = frame_idx / total * 100 if total > 0 else 0
                print(f"  {frame_idx}/{total} frames  ({pct:.1f}%)", end="\r", flush=True)
    finally:
        cap.release()
        writer.release()

    # Re-codificar con moov atom al inicio (necesario para streaming web)
    if ffmpeg_bin and tmp_path and tmp_path.exists():
        try:
            subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(tmp_path),
                 "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                 "-movflags", "+faststart", str(out_path)],
                check=True, capture_output=True,
            )
        finally:
            tmp_path.unlink(missing_ok=True)

    print(f"\n  Listo: {frame_idx} frames escritos.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ia_test",
        description="Genera video anotado con los eventos del JSON de IA.",
    )
    parser.add_argument("video_path", type=Path, help="Video original (mp4).")
    parser.add_argument(
        "--json", type=Path, default=None,
        help="JSON de eventos (por defecto: processed/events/<stem>.json).",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="Ruta de salida (por defecto: processed/annotated/<stem>_annotated.mp4).",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    video_path: Path = args.video_path.resolve()
    if not video_path.exists():
        print(f"Error: video no encontrado: {video_path}", file=sys.stderr)
        return 2

    events_path: Path = args.json or (EVENTS_DIR / f"{video_path.stem}.json")
    if not events_path.exists():
        print(
            f"Error: JSON de eventos no encontrado: {events_path}\n"
            f"Ejecuta primero:  uv run ia.py {args.video_path}",
            file=sys.stderr,
        )
        return 2

    out_path: Path = args.out or (ANNOTATED_DIR / f"{video_path.stem}_annotated.mp4")

    events = _load_events(events_path)
    print(f"Video:    {video_path}")
    print(f"Eventos:  {events_path}  ({len(events)} evento(s))")
    print(f"Salida:   {out_path}")
    for e in events:
        label = LABEL_MAP.get(e["type"], e["type"])
        print(f"  [{e['timestamp_s']:6.2f}s]  {label}  ({e['subtype']})")
    print()

    _annotate_video(video_path, events, out_path)

    print(f"\nVideo anotado guardado en: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
