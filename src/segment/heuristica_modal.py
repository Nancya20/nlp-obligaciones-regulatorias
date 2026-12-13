"""Detector heurístico de modalidad deóntica.

SOLO para estimar distribuciones y estratificar el muestreo. Sus salidas llevan el prefijo heur_ y
NUNCA se usan como etiqueta (ni gold, ni entrenamiento, ni evaluación).
"""
from __future__ import annotations

import re

from .segmentador import sin_tildes

_AUTORIDAD = r"(?:la |el )?(?:arcotel|agencia|directorio|ministerio|ministro|ministra|director(?:a)? ejecutiv[oa]|autoridad|conatel|mintel|supertel|senatel|superintendencia|asamblea|gobierno|gad|municipio)"

_PATRONES = {
    "prohibicion": [
        r"\bse prohibe\b", r"\bqueda(?:n)? prohibid[oa]s?\b", r"\bprohibid[oa]s?\b", r"\bes prohibido\b",
        # "no podra" Y "no SE podra" (la negación con "se" intercalado es la forma más común: "No se podrá
        # aplicar...", caso R7 del manual) — antes solo se reconocía "no podra" sin el "se", y como "prohibicion"
        # se evalúa antes que "permiso" en _PRECEDENCIA, el "podra" suelto lo capturaba "permiso" primero.
        r"\bno (?:se )?(?:podra(?:n)?|debera(?:n)?|debe(?:n)?)\b",
        r"\bno se (?:permite|admitira)\b", r"\bno estara(?:n)? permitid[oa]s?\b",
        r"\bno (?:esta|estan) permitid[oa]s?\b", r"\bno sera(?:n)? (?:permitid|admitid)\w*",
    ],
    "potestad": [
        rf"{_AUTORIDAD}\b.{{0,140}}\b(?:podra|podran|puede|pueden|facultad|autorizar|estara facultad)\w*",
        r"\b(?:atribuciones|facultades|competencias) (?:de|del|de la)\b", r"\bcorresponde(?:ra)? (?:a|al|a la)\b",
        r"\bes (?:competente|facultad)\b",
    ],
    "obligacion": [
        r"\bdebera(?:n)?\b", r"\bdebe(?:n)?\b", r"\best(?:a|an) obligad[oa]s?\b", r"\bobligad[oa]s? a\b",
        r"\btendra(?:n)? (?:la obligacion|que)\b", r"\bes obligacion\b", r"\bes obligatori[oa]\b",
        r"\bhabra(?:n)? de\b", r"\bha(?:n)? de (?:ser|contar|presentar|cumplir|realizar)\b",
    ],
    "permiso": [
        r"\bpodra(?:n)?\b", r"\bpuede(?:n)?\b", r"\btendra(?:n)? derecho\b", r"\btiene(?:n)? derecho\b",
        r"\bse permite\b", r"\best(?:a|an) permitid[oa]s?\b", r"\bpodran? ser\b",
    ],
    "constitutiva": [
        r"\bse entiende por\b", r"\bpara (?:efectos|fines) de (?:la presente|este|esta)\b", r"\bse considera(?:ra)?(?:n)?\b",
        r"\bel presente (?:reglamento|norma|resolucion|acuerdo|instrumento) (?:tiene por objeto|regula|establece|se aplica)\b",
        r"\bambito de aplicacion\b", r"\bse denomina\b", r"\bconsiste en\b", r"\bsignifica\b",
        r"\btiene por (?:objeto|finalidad)\b", r"\bes (?:el|la|los|las|un|una) [a-z ]{3,40} (?:que|de|para)\b",
    ],
}
_RX = {k: [re.compile(p) for p in v] for k, v in _PATRONES.items()}
# orden de precedencia para el único rótulo heurístico de estratificación
_PRECEDENCIA = ["prohibicion", "potestad", "obligacion", "permiso", "constitutiva"]


def detectar(texto: str) -> dict:
    t = sin_tildes(texto.lower())
    encontrados: dict[str, list[str]] = {}
    for clase in _PRECEDENCIA:
        hits = [m.group(0)[:40] for rx in _RX[clase] if (m := rx.search(t))]
        if hits:
            encontrados[clase] = hits
    principal = next((c for c in _PRECEDENCIA if c in encontrados), "ninguna")
    return {
        "heur_modal": principal,
        "heur_n_clases": len(encontrados),
        "heur_marcadores": "; ".join(f"{c}:{h[0]}" for c, h in encontrados.items()),
        # candidato a Tarea B: OBLIGACION o PROHIBICION probables
        "heur_tarea_b": principal in ("obligacion", "prohibicion"),
    }
