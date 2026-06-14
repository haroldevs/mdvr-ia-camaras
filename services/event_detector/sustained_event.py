"""Detector de evento sostenido (anti falso-positivo).

Confirma un evento solo cuando una condicion booleana se mantiene activa
durante >= `min_consecutive_samples` muestras consecutivas. Esto es lo que
evita disparar "ojos cerrados" ante un simple parpadeo: para un conductor
nos interesa el cierre sostenido (microsueno), no el parpadeo normal.

Maquina de estados (una instancia por tipo de evento):

    activa y racha < umbral            -> acumula, no emite
    activa y racha == umbral           -> emite UN evento (flanco de subida)
    activa y ya se emitio el episodio  -> no re-emite
    inactiva                           -> reinicia la racha y rearma

Asi se emite un solo evento por episodio sostenido. El cooldown por tipo
(en el pipeline) agrega proteccion extra contra episodios muy seguidos.

Es el mismo patron que usa el repo de referencia con sus banderas
`left_eye_still_closed` / `yawn_in_progress`, generalizado y parametrizable.
"""

from __future__ import annotations

from dataclasses import dataclass

from services.event_detector.event_record import EventRecord


@dataclass(frozen=True)
class SustainedEventConfig:
    """Parametros de un detector sostenido."""

    event_type: str
    subtype: str
    min_consecutive_samples: int


class SustainedEventDetector:
    """Emite un evento cuando una condicion se sostiene N muestras seguidas."""

    def __init__(self, config: SustainedEventConfig) -> None:
        self._cfg = config
        self._consecutive = 0
        self._fired_this_episode = False

    def reset(self) -> None:
        """Reinicia el estado (usar cuando se pierde de vista al chofer)."""
        self._consecutive = 0
        self._fired_this_episode = False

    def evaluate(
        self,
        active: bool,
        confidence: float,
        timestamp_s: float,
        frame_index: int,
    ) -> EventRecord | None:
        """Registra la muestra y devuelve un evento si se confirma el patron."""
        if not active:
            # Fin del episodio: reiniciar racha y rearmar para el proximo.
            self._consecutive = 0
            self._fired_this_episode = False
            return None

        self._consecutive += 1
        if (
            self._consecutive < self._cfg.min_consecutive_samples
            or self._fired_this_episode
        ):
            return None

        self._fired_this_episode = True
        return EventRecord(
            type=self._cfg.event_type,
            subtype=self._cfg.subtype,
            timestamp_s=timestamp_s,
            frame_index=frame_index,
            details={
                "confidence": round(confidence, 3),
                "consecutive_samples": self._consecutive,
            },
        )
