"""Carga de config.yaml (con hash, para dejar constancia en cada reporte). `NLP_CONFIG` apunta a otra configuracion (p. ej. config_v2.yaml, corpus v2)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]


def cargar(ruta: str | Path | None = None) -> dict:
    p = Path(ruta) if ruta else Path(os.environ.get("NLP_CONFIG") or RAIZ / "config.yaml")
    crudo = p.read_bytes()
    cfg = yaml.safe_load(crudo.decode("utf-8"))
    cfg["_hash"] = hashlib.sha256(crudo).hexdigest()[:12]
    cfg["_raiz"] = RAIZ
    return cfg
