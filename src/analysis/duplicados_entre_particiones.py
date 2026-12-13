"""Casi-duplicados de DOCUMENTO COMPLETO entre particiones (train/val/test/aux_train/gold_ood) — a petición de la
autora, 2026-09-22, tras encontrar que las 5 copias de la Constitución (mismo texto, distinto PDF/sha256) no las
agrupaba la deduplicación exacta por hash del inventario.

Reutiliza el mismo mecanismo de `src/dedup/casi_duplicados.py` (MinHash + LSH + Jaccard exacto sobre shingles de
palabras de texto normalizado: minúsculas, sin tildes, sin espacios/saltos redundantes), pero sobre el texto
COMPLETO de cada documento (`data/interim/textos/<doc_id>.txt`), no por fragmento. No sustituye el dedup de
fragmentos que ya hace `run_fase1` para el anti-leakage del periodo de test contra todo lo anterior — esto es un
chequeo aparte, a nivel de documento, entre particiones (splits), para encontrar el mismo documento republicado o
reescaneado varias veces bajo nombres de archivo distintos.

Uso:  python -m src.analysis.duplicados_entre_particiones
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import pandas as pd

from ..dedup.casi_duplicados import _jaccard, agrupar, normalizar, shingles

# Para decidir cuál de los dos documentos de un par se reporta como "a" (más prioritaria primero).
_PRIORIDAD_PARTICION = {"test": 0, "val": 1, "gold_ood": 2, "gold_competencia": 2, "train": 3, "aux_train": 4}


def cargar_textos(doc_ids: list[str], dir_textos: Path) -> dict[str, str]:
    """{doc_id: texto completo} para los doc_id cuyo archivo data/interim/textos/<doc_id>.txt existe."""
    textos = {}
    for doc_id in doc_ids:
        p = dir_textos / f"{doc_id}.txt"
        if p.exists():
            textos[doc_id] = p.read_text(encoding="utf-8", errors="ignore")
    return textos


def detectar(docs: pd.DataFrame, dir_textos: Path, particiones: tuple[str, ...] = ("train", "val", "test", "aux_train", "gold_ood"),
            k: int = 3, umbral: float = 0.85, num_perm: int = 128, bandas: int = 16, max_bucket: int = 300,
            semilla: int = 42) -> pd.DataFrame:
    """Pares de documentos casi-duplicados (Jaccard >= `umbral` sobre shingles de palabras del texto normalizado
    completo) que caen en particiones DISTINTAS (los pares dentro de la misma partición no se reportan: no son un
    problema de fuga entre conjuntos). Una fila por par, con nombre/partición/dominio de cada uno, el Jaccard
    exacto y si el par involucra `test` o `gold_ood` (`cruza_a_test_o_gold_ood`, la prioridad más alta)."""
    docs = docs.copy()
    sel = docs[docs.doc_id.notna() & docs.split.isin(particiones)].drop_duplicates("doc_id")
    textos_map = cargar_textos(list(sel.doc_id), dir_textos)
    ids = [d for d in sel.doc_id if d in textos_map]
    textos = [textos_map[d] for d in ids]
    if len(textos) < 2:
        return pd.DataFrame(columns=["doc_a", "particion_a", "dominio_a", "doc_b", "particion_b", "dominio_b", "jaccard", "cruza_a_test_o_gold_ood"])

    grupo, _stats = agrupar(textos, k, umbral, num_perm, bandas, max_bucket, semilla)
    info = sel.set_index("doc_id")[["nombre", "split", "dominio"]]
    por_grupo: dict[int, list[int]] = {}
    for pos, g in enumerate(grupo):
        if g >= 0:
            por_grupo.setdefault(int(g), []).append(pos)

    norm = [normalizar(t) for t in textos]
    sh = {i: shingles(norm[i], k) for i in range(len(textos))}
    filas = []
    for miembros in por_grupo.values():
        for i, j in combinations(miembros, 2):
            di, dj = ids[i], ids[j]
            si, sj = info.loc[di], info.loc[dj]
            if si.split == sj.split:
                continue                                  # misma partición: no es fuga entre conjuntos
            jac = _jaccard(sh[i], sh[j])
            if jac < umbral:
                continue
            a, b = (di, dj) if _PRIORIDAD_PARTICION.get(si.split, 9) <= _PRIORIDAD_PARTICION.get(sj.split, 9) else (dj, di)
            sa, sb = info.loc[a], info.loc[b]
            filas.append({"doc_a": sa.nombre, "particion_a": sa.split, "dominio_a": sa.dominio,
                          "doc_b": sb.nombre, "particion_b": sb.split, "dominio_b": sb.dominio,
                          "jaccard": round(float(jac), 3),
                          "cruza_a_test_o_gold_ood": bool({sa.split, sb.split} & {"test", "gold_ood"})})
    out = pd.DataFrame(filas, columns=["doc_a", "particion_a", "dominio_a", "doc_b", "particion_b", "dominio_b", "jaccard", "cruza_a_test_o_gold_ood"])
    if len(out):
        out = out.sort_values(["cruza_a_test_o_gold_ood", "jaccard"], ascending=[False, False]).reset_index(drop=True)
    return out


def main() -> None:
    from ..config import cargar
    cfg = cargar()
    raiz: Path = cfg["_raiz"]
    docs = pd.read_parquet(raiz / "data" / "interim" / "inventario_docs.parquet")
    docs = docs[docs.procesado & docs.doc_id.notna()]
    pares = detectar(docs, raiz / "data" / "interim" / "textos")

    rep = raiz / "reports"
    rep.mkdir(exist_ok=True)
    pares.to_csv(rep / "duplicados_entre_particiones.csv", index=False, encoding="utf-8-sig")
    L = ["# Casi-duplicados de documento completo entre particiones\n",
         f"Umbral Jaccard >= 0.85 sobre shingles de 3 palabras del texto normalizado completo de cada documento. "
         f"**{len(pares)}** pares encontrados entre particiones distintas "
         f"(de ellos, **{int(pares.cruza_a_test_o_gold_ood.sum()) if len(pares) else 0}** involucran `test` o `gold_ood`).\n"]
    if len(pares):
        cols = list(pares.columns)
        L.append("| " + " | ".join(cols) + " |")
        L.append("|" + "|".join("---" for _ in cols) + "|")
        for r in pares.itertuples(index=False):
            L.append("| " + " | ".join(str(v) for v in r) + " |")
    else:
        L.append("Ninguno.\n")
    (rep / "duplicados_entre_particiones.md").write_text("\n".join(L), encoding="utf-8")
    print(f"{len(pares)} pares entre particiones distintas ({int(pares.cruza_a_test_o_gold_ood.sum()) if len(pares) else 0} con test/gold_ood) -> reports/duplicados_entre_particiones.md")


if __name__ == "__main__":
    main()
