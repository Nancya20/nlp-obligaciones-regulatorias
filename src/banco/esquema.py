"""Esquema de salida del banco (esquema APROBADO por el tutor, 2026-11-02) y su validación.

Salida: {"es_obligacion": "si"|"no", "subtipo_no_obligacion": "constitutiva"|null, "pares": [{"tipo": ..., "destinatario": ...|null}], "evidencia": "<frase literal>"}.
`ESQUEMA_JSON` es el JSON Schema que se pasa a la API (salida estructurada); `validar_salida` es la validación REAL, siempre aplicada a lo que devuelve el modelo
(la salida estructurada de un proveedor no sustituye la validación): esquema aprobado (`validar_decision_aprobada`) + evidencia literal del fragmento.
"""
from __future__ import annotations

import json
import re

from ..annotation.registro_anotaciones import AnotacionInvalida, DESTINATARIOS, ES_OBLIGACION_VALORES, SUBTIPOS_NO_OBLIGACION, TIPOS_NORMATIVOS, validar_decision_aprobada

CLAVES = {"es_obligacion", "subtipo_no_obligacion", "pares", "evidencia"}

ESQUEMA_JSON = {
    "type": "object",
    "properties": {
        "es_obligacion": {"type": "string", "enum": list(ES_OBLIGACION_VALORES)},
        "subtipo_no_obligacion": {"anyOf": [{"type": "string", "enum": list(SUBTIPOS_NO_OBLIGACION)}, {"type": "null"}]},
        "pares": {"type": "array", "items": {"type": "object", "properties": {
            "tipo": {"type": "string", "enum": list(TIPOS_NORMATIVOS)},
            "destinatario": {"anyOf": [{"type": "string", "enum": list(DESTINATARIOS)}, {"type": "null"}]}},
            "required": ["tipo", "destinatario"], "additionalProperties": False}},
        "evidencia": {"type": "string"},
    },
    "required": ["es_obligacion", "subtipo_no_obligacion", "pares", "evidencia"],
    "additionalProperties": False,
}


class SalidaInvalida(ValueError):
    pass


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def colapsar_pares_repetidos(pares: list) -> list:
    """Regla R7 de la guía de anotación (clase a, determinista): los pares idénticos (mismo tipo y mismo destinatario) se colapsan en uno, en el orden de la primera aparición. No cambia la decisión
    (el conjunto de pares es el mismo). Se aplica igual a las predicciones del banco y a las anotaciones humanas (decisión de la investigadora, 2026-11-17, antes de abrir el test).
    Solo colapsa pares bien formados (tipo y destinatario de texto o nulos); lo demás lo rechaza la validación posterior."""
    vistos, salida = set(), []
    for p in pares:
        t, d = p.get("tipo"), p.get("destinatario")
        if isinstance(t, str) and (d is None or isinstance(d, str)):
            if (t, d) in vistos:
                continue
            vistos.add((t, d))
        salida.append(p)
    return salida


def validar_salida(texto: str, fragmento: str) -> dict:
    """Devuelve {"es_obligacion", "subtipo_no_obligacion", "pares", "evidencia"} o lanza `SalidaInvalida` con el motivo. Los pares repetidos se colapsan (R7) en lugar de rechazarse."""
    try:
        obj = json.loads(texto)
    except (TypeError, ValueError) as e:
        raise SalidaInvalida(f"no es JSON: {e}") from e
    if not isinstance(obj, dict) or set(obj) != CLAVES:
        raise SalidaInvalida(f"claves esperadas {sorted(CLAVES)}, recibidas {sorted(obj) if isinstance(obj, dict) else type(obj).__name__}")
    pares = obj["pares"]
    if not isinstance(pares, list) or any(not isinstance(p, dict) or set(p) != {"tipo", "destinatario"} for p in pares):
        raise SalidaInvalida("pares debe ser una lista de {tipo, destinatario}")
    pares = colapsar_pares_repetidos(pares)
    try:
        validar_decision_aprobada({"es_obligacion": obj["es_obligacion"], "subtipo_no_obligacion": obj["subtipo_no_obligacion"], "pares": pares})
    except AnotacionInvalida as e:
        raise SalidaInvalida(str(e)) from e
    ev = obj["evidencia"]
    if not isinstance(ev, str):
        raise SalidaInvalida("evidencia debe ser texto")
    if obj["es_obligacion"] == "si" and not ev.strip():
        raise SalidaInvalida("con es_obligacion = si la evidencia no puede estar vacía")
    if ev.strip() and _norm(ev) not in _norm(fragmento):
        raise SalidaInvalida("la evidencia no es una frase literal del fragmento")
    return {"es_obligacion": obj["es_obligacion"], "subtipo_no_obligacion": obj["subtipo_no_obligacion"], "pares": pares, "evidencia": ev}
