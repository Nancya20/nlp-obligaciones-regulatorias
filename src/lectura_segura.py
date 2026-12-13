"""Lectura de `fragmentos.parquet` para quien NO produce los splits: filtra por split AL LEER y exige columnas explícitas.

Origen: el 2026-11-09 un script exploratorio hizo `pd.read_parquet(fragmentos.parquet)` sin filtro (todas las columnas, incluido `texto`, y todos los splits,
test y gold incluidos). No se mostró ni guardó texto de test/gold, pero el contenido quedó cargado en memoria. Reglas que evitan que se repita
(`docs/decisiones/lectura_parquet_fragmentos.md`; las vigila `tests/test_lectura_parquet_estatica.py`):

- `leer_fragmentos`: solo los splits de desarrollo (`train`, `val`, `aux_train`), columnas explícitas, filtro con `filters=` de pyarrow
  (el resultado nunca contiene filas de otro split). Puede incluir `texto`.
- `leer_metadatos`: todos los splits, pero **sin `texto`**, columnas explícitas y pasando por `src.guard` (queda en `reports/test_access.log`).
- Solo los PRODUCTORES de los splits (lista blanca en el documento y en la prueba) pueden leer el parquet completo.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SPLITS_DESARROLLO = frozenset({"train", "val", "aux_train"})


class LecturaNoPermitida(PermissionError):
    pass


def columnas_disponibles(ruta) -> list[str]:
    """Nombres de las columnas del parquet; lee solo el esquema, ningún dato."""
    import pyarrow.parquet as pq
    return list(pq.read_schema(Path(ruta)).names)


def leer_fragmentos(ruta, splits, columnas) -> pd.DataFrame:
    if columnas is None or len(list(columnas)) == 0:
        raise LecturaNoPermitida("hay que indicar las columnas explicitamente (no se leen todas)")
    splits = [splits] if isinstance(splits, str) else list(splits)
    if not splits:
        raise LecturaNoPermitida("hay que indicar al menos un split")
    prohibidos = sorted(set(splits) - SPLITS_DESARROLLO)
    if prohibidos:
        raise LecturaNoPermitida(f"splits no permitidos aqui: {prohibidos}; el test y el gold solo se abren con src.guard")
    cols = list(dict.fromkeys(list(columnas) + ["split"]))
    return pd.read_parquet(Path(ruta), columns=cols, filters=[("split", "in", splits)])


def leer_metadatos(ruta, columnas, proposito: str, recurso: str) -> pd.DataFrame:
    """Todas las filas (todos los splits) pero solo metadatos: nunca `texto`; el acceso queda en el registro del test."""
    cols = list(columnas or [])
    if not cols:
        raise LecturaNoPermitida("hay que indicar las columnas explicitamente (no se leen todas)")
    if "texto" in cols:
        raise LecturaNoPermitida("leer_metadatos no lee `texto`; para texto use leer_fragmentos (solo splits de desarrollo)")
    from . import guard
    guard.autorizar_test(recurso, proposito)
    return pd.read_parquet(Path(ruta), columns=cols)
