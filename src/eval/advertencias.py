"""Avisos de validez que acompañan a las tablas y a las figuras.

La validación tiene **9 documentos** (corpus v2): el IC por documento (bootstrap de conglomerados) es poco fiable con menos de 10. `metricas.evaluar_con_ic`
ya marca `ic_poco_fiable`; aquí está el texto del aviso y la función que lo estampa en una figura, para que ninguna cifra con IC salga sin él.
"""
from __future__ import annotations

import pandas as pd

MIN_DOCUMENTOS = 10


def ic_poco_fiable(n_documentos: int | None, minimo: int = MIN_DOCUMENTOS) -> bool:
    return n_documentos is not None and n_documentos < minimo


def aviso_ic(n_documentos: int | None, split: str = "validation", minimo: int = MIN_DOCUMENTOS) -> str:
    """Texto del aviso, o cadena vacía si el número de documentos alcanza para un IC por documento."""
    if not ic_poco_fiable(n_documentos, minimo):
        return ""
    return (f"IC por documento poco fiable: {split} tiene {n_documentos} documentos (mínimo {minimo}). "
            "Léase como orden de magnitud, no como intervalo.")


def con_aviso(tabla: pd.DataFrame, split: str = "validation") -> pd.DataFrame:
    """Copia de la tabla con la columna `aviso` (vacía donde el IC es fiable). Necesita `n_documentos`."""
    if "n_documentos" not in tabla:
        return tabla.assign(aviso="")
    return tabla.assign(aviso=[aviso_ic(None if pd.isna(n) else int(n), split) for n in tabla.n_documentos])


def marcar_figura(fig, n_documentos: int | None, split: str = "validation", minimo: int = MIN_DOCUMENTOS) -> str:
    """Estampa el aviso al pie de una figura de matplotlib cuando el IC no es fiable. Devuelve el texto estampado ('' si no hizo falta)."""
    texto = aviso_ic(n_documentos, split, minimo)
    if texto:
        fig.text(0.5, 0.005, texto, ha="center", va="bottom", fontsize=7, color="#a15c07", wrap=True)
    return texto
