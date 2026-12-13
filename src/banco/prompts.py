"""Construcción del prompt de cada brazo (Z, F, R) a partir de la configuración versionada. Función pura: mismo (config, brazo, fragmento, contexto) → mismo prompt."""
from __future__ import annotations

import json

from .config import Config


def _respuesta_json(r: dict) -> str:
    return json.dumps({"es_obligacion": r["es_obligacion"], "subtipo_no_obligacion": r["subtipo_no_obligacion"], "pares": r["pares"], "evidencia": r["evidencia"]},
                      ensure_ascii=False)


def construir_prompt(cfg: Config, brazo: str, fragmento: str, contexto: list[dict] | None = None) -> tuple[str, str]:
    """(sistema, usuario). `contexto` son los fragmentos recuperados (solo el brazo R); cada uno con `texto`."""
    b = cfg.brazo(brazo)
    bloque_ejemplos = ""
    if b["ejemplos"]:
        e = cfg.bloques["bloque_ejemplos"]
        bloque_ejemplos = e["encabezado"] + "".join(e["ejemplo"].format(texto=x["texto"], respuesta=_respuesta_json(x["respuesta"])) for x in cfg.ejemplos)
    bloque_contexto = ""
    if b["contexto"]:
        c = cfg.bloques["bloque_contexto"]
        limite = int(cfg.rag["max_caracteres_por_contexto"])
        items = [x["texto"][:limite] for x in (contexto or [])]
        if items:
            bloque_contexto = c["encabezado"] + "".join(c["item"].format(texto=t) for t in items)
    usuario = cfg.plantilla.replace("{{bloque_ejemplos}}", bloque_ejemplos).replace("{{bloque_contexto}}", bloque_contexto).replace("{{fragmento}}", fragmento)
    return cfg.sistema, usuario
