"""Verificación de fuga en la prueba por grupos de duplicados ya guardados (herramienta, 2026-11-24).

Cuenta cuántos fragmentos del conjunto de referencia (o de cualquier lista de identificadores) comparten GRUPO de duplicados exactos o casi duplicados (MinHash, Jaccard >= 0,85 sobre
trigramas de palabras, 128 permutaciones; `src/dedup/casi_duplicados.py`, columna `grupo` de `fragmentos.parquet`, -1 = sin par) con fragmentos de entrenamiento, validación o auxiliar, con otros fragmentos
de la partición de prueba, con fragmentos excluidos y dentro de la propia lista. Lee SOLO las columnas `frag_id`, `split` y `grupo` (identificadores y metadatos; ningún texto, ninguna etiqueta). Los
identificadores se toman de las predicciones guardadas de un sistema (solo la clave `frag_id`).
Por pantalla y en el JSON solo conteos.

Uso:  python tools/verificar_duplicados_prueba.py --fragmentos fragmentos.parquet --predicciones CARPETA --salida duplicados_prueba.json [--sistema B1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ENTRENAMIENTO = {"train", "val", "aux_train"}


def contar(tabla, ids: set[str]) -> dict:
    """`tabla`: DataFrame con frag_id, split y grupo (grupo = -1 sin par). Devuelve solo conteos."""
    en_lista = tabla[tabla.frag_id.isin(ids)]
    if len(en_lista) != len(ids):
        raise ValueError(f"{len(ids) - len(en_lista)} identificadores no están en la tabla de fragmentos")
    con_grupo = en_lista[en_lista.grupo >= 0]
    resto = tabla[~tabla.frag_id.isin(ids) & (tabla.grupo >= 0)]
    splits_por_grupo = resto.groupby("grupo").split.agg(set).to_dict()
    dentro = con_grupo.groupby("grupo").size()
    out = {"fragmentos": len(ids), "con_grupo_de_duplicados": int(len(con_grupo)),
           "en_grupo_con_entrenamiento_validacion_o_auxiliar": 0, "en_grupo_con_otros_fragmentos_de_la_particion_de_prueba": 0, "en_grupo_con_fragmentos_excluidos": 0,
           "en_grupo_con_otro_fragmento_de_la_propia_lista": int(dentro[dentro > 1].sum()) if len(dentro) else 0,
           "splits_de_la_lista": {k: int(v) for k, v in en_lista.split.value_counts().items()}}
    for g in con_grupo.grupo:
        sp = splits_por_grupo.get(g, set())
        out["en_grupo_con_entrenamiento_validacion_o_auxiliar"] += bool(sp & ENTRENAMIENTO)
        out["en_grupo_con_otros_fragmentos_de_la_particion_de_prueba"] += "test" in sp
        out["en_grupo_con_fragmentos_excluidos"] += "excluido" in sp
    return out


def main(argv: list[str] | None = None) -> int:
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fragmentos", type=Path, required=True)
    ap.add_argument("--predicciones", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--sistema", default="B1")
    a = ap.parse_args(argv)
    ids = {json.loads(l)["frag_id"] for l in (a.predicciones / f"{a.sistema}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    tabla = pq.read_table(a.fragmentos, columns=["frag_id", "split", "grupo"]).to_pandas()
    res = {**contar(tabla, ids), "umbral_jaccard": 0.85, "nota": "grupos ya guardados por identificador; sin texto ni etiquetas; no se rehízo la deduplicación"}
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    a.salida.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "nota"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
