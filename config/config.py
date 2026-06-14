"""Configuracion central del pipeline IA: rutas, modelos y umbrales.

Centralizar los parametros aqui permite ajustarlos sin tocar la logica
del pipeline. Los valores estan elegidos para muestreo a 1-2 fps.

Deteccion de somnolencia
------------------------
Se basa en el enfoque del repositorio de referencia
`tyrerodr/real-time-drowsy-driving-detection`:

- MediaPipe Face Mesh recorta las regiones de cada ojo y la boca.
- Dos modelos YOLO de deteccion clasifican esas regiones:
    * `detecteye`  -> "open eye" / "close eye"
    * `detectyawn` -> "yawn" / "no yawn"

Un evento NO se dispara al primer frame: se exige que el patron se
mantenga durante varias muestras consecutivas (ver detectores de
evento sostenido).
"""

from __future__ import annotations

from pathlib import Path

# --- Rutas base ---
ROOT_DIR = Path(__file__).resolve().parent.parent

ASSETS_DIR = ROOT_DIR / "assets"
PROCESSED_DIR = ROOT_DIR / "processed"
EVENTS_DIR = PROCESSED_DIR / "events"
LOGS_DIR = PROCESSED_DIR / "logs"
MODELS_DIR = ROOT_DIR / "models"

# --- Modelos ---
# YOLO general (persona + celular COCO).
YOLO_GENERAL_MODEL = "yolo11n.pt"

# Modelo de landmarks faciales de MediaPipe (Tasks API). La API legacy
# `mp.solutions.face_mesh` fue removida en mediapipe >= 0.10.21, por eso
# usamos FaceLandmarker, que necesita este archivo `.task` en disco.
FACE_LANDMARKER_MODEL: Path = MODELS_DIR / "face_landmarker.task"

# Modelos YOLO de somnolencia (descargados del repo de referencia).
EYE_MODEL_PATH: Path = MODELS_DIR / "detecteye.pt"
YAWN_MODEL_PATH: Path = MODELS_DIR / "detectyawn.pt"

# --- Confianzas minimas ---
MIN_PERSON_CONFIDENCE: float = 0.45
MIN_PHONE_CONFIDENCE: float = 0.40

# Umbrales del modelo de ojos/bostezo (replican el repo de referencia).
# La clase "negativa" requiere mas confianza para aceptarse; asi el
# sistema queda sesgado a detectar somnolencia (mas sensible).
#   - "open eye" se acepta solo si confianza > EYE_OPEN_MIN_CONFIDENCE.
#   - "no yawn"  se acepta solo si confianza > YAWN_NEGATIVE_MIN_CONFIDENCE.
# "close eye" y "yawn" se aceptan con cualquier confianza.
EYE_OPEN_MIN_CONFIDENCE: float = 0.30
YAWN_NEGATIVE_MIN_CONFIDENCE: float = 0.50

# --- Muestreo de video ---
# Frames por segundo a procesar (1-2 fps recomendado por temas de recursos).
SAMPLE_FPS: float = 1.0

# --- Cooldown por tipo de evento (en segundos de video) ---
# No se vuelve a registrar un evento del mismo tipo hasta pasado este tiempo.
PHONE_EVENT_COOLDOWN_S: float = 60.0
CLOSED_EYES_EVENT_COOLDOWN_S: float = 30.0
YAWN_EVENT_COOLDOWN_S: float = 30.0

# --- Patron sostenido (anti falso-positivo) ---
# Muestras consecutivas que deben cumplir la condicion para confirmar el
# evento. A SAMPLE_FPS=1.0 cada muestra equivale a ~1 segundo de video.
#
# Es un conductor: no queremos disparar "ojos cerrados" ante un simple
# parpadeo, sino ante un cierre sostenido (microsueno). De ahi que se
# exijan varias muestras seguidas.
CLOSED_EYES_MIN_CONSECUTIVE_SAMPLES: int = 8  # ~3 s con ojos cerrados
YAWN_MIN_CONSECUTIVE_SAMPLES: int = 4  # ~2 s de bostezo
