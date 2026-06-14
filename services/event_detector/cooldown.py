"""Cooldown por tipo de evento (en segundos de video).

Evita registrar varios eventos del mismo tipo en rafaga. El tiempo
se mide sobre la linea del video, no sobre el wall-clock.
"""

from __future__ import annotations


class CooldownTracker:
    """Rastrea el ultimo timestamp por tipo de evento."""

    def __init__(self) -> None:
        self._last_fired_s: dict[str, float] = {}

    def can_fire(self, event_type: str, now_s: float, cooldown_s: float) -> bool:
        last = self._last_fired_s.get(event_type)
        if last is None:
            return True
        return (now_s - last) >= cooldown_s

    def mark_fired(self, event_type: str, now_s: float) -> None:
        self._last_fired_s[event_type] = now_s
