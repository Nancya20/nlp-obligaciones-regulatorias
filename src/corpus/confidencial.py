"""Documentos confidenciales (normativa interna de operadores u otros marcados `confidencial: true`).

Decisión de la autora (2026-09-21): pueden usarse para entrenar (aux_train) pero NINGÚN fragmento suyo se cita en reportes, anexos ni
ejemplos del manual. Este módulo es el único punto que decide qué es citable; todo lo que escriba texto de fragmentos a un reporte, anexo o
ejemplo debe pasar por `solo_citables` o `exigir_citables`.
"""
from __future__ import annotations

import pandas as pd


class FragmentoConfidencial(RuntimeError):
    """Se intentó citar un fragmento de un documento confidencial."""


def ids_confidenciales(docs: pd.DataFrame) -> set[str]:
    if "confidencial" not in docs:
        return set()
    m = docs.confidencial.fillna(False).astype(bool)
    return set(docs.loc[m & docs.doc_id.notna(), "doc_id"])


def solo_citables(df: pd.DataFrame, confidenciales: set[str], col: str = "doc_id") -> pd.DataFrame:
    """Quita las filas de documentos confidenciales (para listas de ejemplos, muestras de revisión, tablas con extractos)."""
    return df[~df[col].isin(confidenciales)]


def exigir_citables(df: pd.DataFrame, confidenciales: set[str], col: str = "doc_id", donde: str = "") -> None:
    """Falla si `df` contiene fragmentos de documentos confidenciales; se usa antes de escribir cualquier salida que cite texto."""
    malos = sorted(set(df[col]) & set(confidenciales))
    if malos:
        raise FragmentoConfidencial(f"{donde or 'salida'}: contiene fragmentos de {len(malos)} documento(s) confidencial(es): {malos[:5]}")
