"""Configuracion centralizada del logging.

El pipeline de video solo escribe a archivo. El servicio HLS puede ademas
emitir eventos de conexion/desconexion en consola con `console=True`.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

LOGGER_NAME: str = "ia_camera"
LOG_FORMAT: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
CONSOLE_FORMAT: str = "%(asctime)s [%(levelname)s] %(message)s"
CONSOLE_DATEFMT: str = "%H:%M:%S"


def setup_file_logger(
    log_path: Path,
    level: int = logging.INFO,
    console: bool = False,
    name: str | None = None,
) -> logging.Logger:
    """Crea/reusa el logger y lo conecta a `log_path` (sobreescribiendo).

    Se eliminan handlers previos para soportar runs sucesivos en el mismo
    proceso (tests, batch). El logger NO propaga al root logger.
    Con `console=True` se agrega un StreamHandler (INFO+) para mostrar
    eventos de conexion en la terminal.
    Usar `name` para distinguir loggers concurrentes (ej. multi-camara).
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name or LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logger.addHandler(file_handler)

    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(
            logging.Formatter(CONSOLE_FORMAT, datefmt=CONSOLE_DATEFMT)
        )
        logger.addHandler(console_handler)

    return logger


def get_logger() -> logging.Logger:
    """Logger compartido. Solo emite si `setup_file_logger` fue llamado."""
    return logging.getLogger(LOGGER_NAME)
