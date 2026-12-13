"""Submuestra de validation SIN COPIAS de train para probar los brazos (unos 100 fragmentos) y la referencia débil con que se mide.

Universo: fragmentos del split `val` (validation), candidatos, en parte dispositiva o anexo, con clase heurística, **sin copia en train** (ni el mismo texto, SHA-256,
ni el mismo grupo de casi-duplicados, Jaccard de shingles >= 0,85). Muestreo estratificado por clase heurística con cuotas fijas y semilla 42; las clases raras entran
completas (sobremuestreo: la prevalencia de la submuestra NO es la natural, así que sirve para comparar brazos, no para estimar prevalencias).

REFERENCIA DÉBIL: validation no tiene etiquetas humanas; la referencia es la clase heurística traducida al esquema aprobado (supervisión débil), con el mapeo del
documento de propuesta (`docs/decisiones/etiquetas_entrenamiento_PROPUESTA.md`): obligacion → (si, mandato); prohibicion → (si, prohibicion); permiso y potestad →
(si, habilitacion); constitutiva → (no, constitutiva); ninguna → no. El destinatario NO tiene referencia (la heurística no lo da), así que no se mide aquí. Medir contra
esta referencia mide el acuerdo con la heurística, no la verdad: sirve para comparar brazos entre sí y detectar fallos, no para concluir exactitud.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..lectura_segura import leer_fragmentos

RAIZ = Path(__file__).resolve().parents[2]
SEMILLA = 42
CUOTAS = {"prohibicion": 4, "constitutiva": 10, "potestad": 10, "permiso": 21, "obligacion": 30, "ninguna": 25}      # 100 en total
MAPEO_DEBIL = {
    "obligacion": ("si", "mandato"), "prohibicion": ("si", "prohibicion"), "permiso": ("si", "habilitacion"), "potestad": ("si", "habilitacion"),
    "constitutiva": ("no", None), "ninguna": ("no", None),
}


def _sha(t) -> str:
    return hashlib.sha256(str(t).encode("utf-8")).hexdigest()


def referencia_debil(heur_modal: str) -> dict:
    """Decisión de referencia (esquema aprobado) de una clase heurística; sin destinatario (pares con destinatario None)."""
    es, tipo = MAPEO_DEBIL[heur_modal]
    return {"es_obligacion": es, "subtipo_no_obligacion": "constitutiva" if heur_modal == "constitutiva" else None,
            "pares": [{"tipo": tipo, "destinatario": None}] if es == "si" else []}


def universo(fragmentos: pd.DataFrame) -> pd.DataFrame:
    """Candidatos de `val` en dispositivo/anexo con clase heurística y sin copia en train. `fragmentos` trae split, candidato, seccion, texto, grupo, heur_modal."""
    tr = fragmentos[fragmentos.split == "train"]
    shas, grupos = set(tr.texto.map(_sha)), set(tr.grupo.dropna()) - {-1}
    v = fragmentos[(fragmentos.split == "val") & fragmentos.candidato.astype(bool) & fragmentos.seccion.isin(["dispositivo", "anexo"]) & fragmentos.heur_modal.notna()]
    copia = v.texto.map(_sha).isin(shas) | v.grupo.isin(grupos)
    return v[~copia].reset_index(drop=True)


def muestra_validacion(fragmentos: pd.DataFrame | None = None, cuotas: dict | None = None, semilla: int = SEMILLA) -> pd.DataFrame:
    if fragmentos is None:
        fragmentos = leer_fragmentos(RAIZ / "data" / "interim_v2" / "fragmentos.parquet", ["train", "val"],
                                     ["frag_id", "doc_id", "split", "candidato", "seccion", "texto", "grupo", "heur_modal"])      # el test y el gold ni se cargan en memoria
    u = universo(fragmentos)
    rng = np.random.default_rng(semilla)
    partes = []
    for clase, n in (cuotas or CUOTAS).items():
        g = u[u.heur_modal == clase].sort_values("frag_id")
        idx = rng.permutation(len(g))[: min(n, len(g))]
        partes.append(g.iloc[sorted(idx)])
    m = pd.concat(partes).sort_values("frag_id").reset_index(drop=True)
    assert set(m.split) == {"val"}
    return m[["frag_id", "doc_id", "texto", "grupo", "heur_modal"]]
