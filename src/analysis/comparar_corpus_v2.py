"""Compara el corpus v2 (`data/interim_v2`, limpieza corregida) con el actual (`data/interim`, v1), documento por documento. Solo conteos e ids; no imprime texto.

Qué comprueba (P3 del plan `docs/decisiones/plan_corpus_v2_limpieza.md`):
  1. Documentos presentes en cada versión y columnas del inventario que difieren.
  2. Texto limpio: documentos cuyo texto es idéntico y documentos cuyo texto cambia.
  3. En los documentos con texto idéntico, los fragmentos deben ser idénticos (todas las columnas); cualquier diferencia ahí es un efecto no previsto.
  4. En los documentos con texto distinto: cuántos fragmentos cambian, y si el split, la deduplicación o las marcas de exclusión de algún documento cambian.
Lee los textos de todos los documentos (también los de test) de forma programática; queda registrado con `autorizar_test(..., "fase1_inventario")`.

Uso: python -m src.analysis.comparar_corpus_v2 [--salida experiments/limpieza_v2]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from ..guard import autorizar_test
from ..lectura_segura import columnas_disponibles, leer_metadatos

RAIZ = Path(__file__).resolve().parents[2]
COLUMNAS_ESPERADAS_AL_CAMBIAR_EL_TEXTO = {"n_caracteres_limpios", "n_fragmentos", "n_candidatos", "n_paginas_con_texto_util"}


def _h(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def comparar(v1: Path, v2: Path) -> dict:
    inv1 = pd.read_parquet(v1 / "inventario_docs.parquet")
    inv2 = pd.read_parquet(v2 / "inventario_docs.parquet")
    # solo metadatos (nunca `texto`): la comparacion del texto se hace por la huella de textos/<doc>.txt
    fr1 = leer_metadatos(v1 / "fragmentos.parquet", [c for c in columnas_disponibles(v1 / "fragmentos.parquet") if c != "texto"], "fase1_inventario", f"{v1.name}: comparacion de metadatos de fragmentos (sin texto)")
    fr2 = leer_metadatos(v2 / "fragmentos.parquet", [c for c in columnas_disponibles(v2 / "fragmentos.parquet") if c != "texto"], "fase1_inventario", f"{v2.name}: comparacion de metadatos de fragmentos (sin texto)")
    out: dict = {}
    c1, c2 = inv1[inv1.doc_id.notna()].drop_duplicates("doc_id").set_index("doc_id"), inv2[inv2.doc_id.notna()].drop_duplicates("doc_id").set_index("doc_id")
    out["documentos"] = {"v1": len(c1), "v2": len(c2), "solo_v1": sorted(set(c1.index) - set(c2.index)), "solo_v2": sorted(set(c2.index) - set(c1.index)),
                         "filas_inventario": {"v1": len(inv1), "v2": len(inv2)}}
    comunes = sorted(set(c1.index) & set(c2.index))
    # 2. texto
    cambia, igual = [], []
    for d in comunes:
        a, b = v1 / "textos" / f"{d}.txt", v2 / "textos" / f"{d}.txt"
        if a.exists() and b.exists():
            (igual if _h(a) == _h(b) else cambia).append(d)
    out["texto"] = {"identico": len(igual), "cambia": len(cambia), "sin_texto_en_alguna": len(comunes) - len(igual) - len(cambia)}
    split = c1["split"]
    out["texto_por_split"] = {s: {"identico": sum(split[d] == s for d in igual), "cambia": sum(split[d] == s for d in cambia)} for s in sorted(split.dropna().unique(), key=str)}
    # 1. columnas del inventario
    cols = [c for c in c1.columns if c in c2.columns]
    difieren = {}
    for c in cols:
        a, b = c1.loc[comunes, c], c2.loc[comunes, c]
        distintos = ~((a == b) | (a.isna() & b.isna()))
        if int(distintos.sum()):
            difieren[c] = {"documentos": int(distintos.sum()), "de_texto_cambiado": int(distintos[distintos.index.isin(cambia)].sum()),
                           "de_texto_identico": int(distintos[distintos.index.isin(igual)].sum())}
    out["inventario_columnas_que_difieren"] = difieren
    out["columnas_solo_en_una_version"] = {"v1": sorted(set(c1.columns) - set(c2.columns)), "v2": sorted(set(c2.columns) - set(c1.columns))}
    # 3. fragmentos de documentos con texto idéntico
    columnas_f = [c for c in fr1.columns if c in fr2.columns]
    f1, f2 = fr1.set_index("frag_id"), fr2.set_index("frag_id")
    id_igual = fr1[fr1.doc_id.isin(igual)].frag_id
    faltan_en_v2 = sorted(set(id_igual) - set(f2.index))
    sobran_en_v2 = sorted(set(fr2[fr2.doc_id.isin(igual)].frag_id) - set(f1.index))
    comunes_f = [i for i in id_igual if i in f2.index]
    dif_col = {}
    a, b = f1.loc[comunes_f], f2.loc[comunes_f]
    for c in [c for c in columnas_f if c != "frag_id"]:
        x, y = a[c], b[c]
        n = int((~((x == y) | (x.isna() & y.isna()))).sum()) if x.dtype != object or not x.map(lambda v: hasattr(v, "__len__") and not isinstance(v, str)).any() else None
        if n:
            dif_col[c] = n
    out["fragmentos_de_documentos_con_texto_identico"] = {"fragmentos_v1": len(id_igual), "faltan_en_v2": len(faltan_en_v2), "nuevos_en_v2": len(sobran_en_v2),
                                                           "columnas_con_diferencias": dif_col, "ejemplo_faltan": faltan_en_v2[:5]}
    # 4. documentos con texto distinto
    cam = set(cambia)
    n1, n2 = fr1[fr1.doc_id.isin(cam)].groupby("doc_id").size(), fr2[fr2.doc_id.isin(cam)].groupby("doc_id").size()
    out["fragmentos_de_documentos_con_texto_distinto"] = {"v1": int(n1.sum()), "v2": int(n2.sum()), "documentos_con_distinto_numero_de_fragmentos": int((n1.reindex(sorted(cam)).fillna(0) != n2.reindex(sorted(cam)).fillna(0)).sum())}
    ids1, ids2 = set(fr1[fr1.doc_id.isin(cam)].frag_id), set(fr2[fr2.doc_id.isin(cam)].frag_id)
    out["fragmentos_de_documentos_con_texto_distinto"]["frag_id_que_solo_existen_en_v1"] = len(ids1 - ids2)
    out["fragmentos_de_documentos_con_texto_distinto"]["frag_id_que_solo_existen_en_v2"] = len(ids2 - ids1)
    movimientos = {}
    for c in ("split", "dominio", "tipo_documento", "excluido_motivo", "periodo", "grupo", "excluir_aux_train", "excluir_gold_ood", "acto_normativo"):
        if c in c1.columns and c in c2.columns:
            a_, b_ = c1.loc[comunes, c], c2.loc[comunes, c]
            mov = ~((a_ == b_) | (a_.isna() & b_.isna()))
            if int(mov.sum()):
                movimientos[c] = {"documentos": int(mov.sum()), "ids": sorted(mov[mov].index)[:40]}
    out["cambios_de_asignacion_por_documento"] = movimientos
    out["huellas"] = {n: {"v1": _h(v1 / n), "v2": _h(v2 / n)} for n in ("inventario_docs.csv", "fragmentos.parquet", "candidatos_test_periodo.parquet", "pool_gold_telecom.parquet") if (v1 / n).exists() and (v2 / n).exists()}
    out["_ids_texto_cambia"] = cambia
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--salida", type=Path, default=RAIZ / "experiments" / "limpieza_v2")
    a = ap.parse_args()
    autorizar_test("data/interim e interim_v2: comparacion documento por documento del corpus v1 y v2; solo conteos e ids", "fase1_inventario")
    r = comparar(RAIZ / "data" / "interim", RAIZ / "data" / "interim_v2")
    a.salida.mkdir(parents=True, exist_ok=True)
    (a.salida / "comparacion_v1_v2.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    cambia = r.pop("_ids_texto_cambia")
    print(json.dumps(r, ensure_ascii=False, indent=1, default=str)[:6000])
    print("documentos con texto distinto:", len(cambia))


if __name__ == "__main__":
    main()
