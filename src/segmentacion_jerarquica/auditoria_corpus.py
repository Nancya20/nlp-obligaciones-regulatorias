"""Reporte por split de dos hallazgos de la auditoría de la LOT: numeración decimal y pérdida de palabras (con pérdida del sujeto).

Solo conteos. Lee el texto limpio y la caché de extracción de todos los documentos (también los de test) de forma programática, igual que
`run_fase1`; **no imprime ni guarda texto**. El acceso queda registrado con `autorizar_test(..., "fase1_inventario")`.

Definiciones (fijadas antes de calcular):
- Documento con numeración decimal: el parser jerárquico reconoce al menos un subnumeral (ver `parser._subnumeral`: su padre existe y el índice es plausible).
- Fragmento con numeración decimal: fragmento de la Fase 1 (`fragmentos.parquet`) que se solapa con la línea de un subnumeral (etiqueta incluida).
- Documento con pérdida de palabras: la limpieza eliminó al menos una línea de cuerpo declarada membrete (`auditoria.clasificar_claves`).
- Pérdida del sujeto: corrida de palabras eliminadas que EMPIEZA una oración y tras la cual la oración continúa (p. ej. «La Agencia de Regulación y
  Control de las» antes de «Telecomunicaciones podrá…»). Es un indicador de la forma de la pérdida, no un juicio gramatical.
- Fragmento con pérdida: fragmento cuyo rango contiene el comienzo de la siguiente palabra conservada tras una pérdida (con pérdida del sujeto: solo las
  corridas que empiezan oración).
- Se evalúan los documentos de texto nativo cuyo texto limpio se REPRODUCE exactamente desde la caché de extracción; el resto (OCR, no reproducibles)
  se cuenta aparte y no entra en los porcentajes.

Uso: python -m src.segmentacion_jerarquica.auditoria_corpus [--salida experiments/segmentacion/auditoria]
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ..guard import autorizar_test
from . import auditoria as A
from .parser import construir_arbol

RAIZ = Path(__file__).resolve().parents[2]
ORDEN_SPLITS = ["train", "val", "test", "aux_train", "gold_ood", "gold_competencia", "excluido", "sin_fecha"]


def _paginas(sha: str) -> list[str] | None:
    ruta = RAIZ / "data" / "interim" / "cache_extraccion" / f"{sha}.json.gz"
    if not ruta.exists():
        return None
    with gzip.open(ruta, "rt", encoding="utf-8") as fh:
        d = json.load(fh)
    return None if d.get("error") else d["paginas"]


def _fragmentos_que_contienen(starts: list[int], ends: list[int], offsets: list[int]) -> set[int]:
    """Índices de los fragmentos cuyo [start, end) contiene alguno de los offsets (fragmentos ordenados por start)."""
    hit = set()
    for o in offsets:
        i = bisect.bisect_right(starts, o) - 1
        if i >= 0 and o < ends[i]:
            hit.add(i)
    return hit


def _fragmentos_solapados(starts: list[int], ends: list[int], rangos: list[tuple[int, int]]) -> set[int]:
    hit = set()
    for a, b in rangos:
        i = max(0, bisect.bisect_right(starts, a) - 1)
        while i < len(starts) and starts[i] < b:
            if ends[i] > a:
                hit.add(i)
            i += 1
    return hit


def auditar_documento(doc_id: str, sha: str, frag: pd.DataFrame, dir_textos: Path) -> dict:
    paginas = _paginas(sha)
    ruta_txt = dir_textos / f"{doc_id}.txt"
    if paginas is None or not ruta_txt.exists():
        return {"doc_id": doc_id, "estado": "sin_cache_o_texto"}
    disco = ruta_txt.read_text(encoding="utf-8")
    ref, cls = A.texto_referencia_marcado(paginas)
    cur = A.texto_actual(paginas)
    if cur != disco:
        return {"doc_id": doc_id, "estado": "no_reproducible"}              # típicamente OCR: el texto base no sale solo de la caché
    if not A.consistente(ref, cur):
        return {"doc_id": doc_id, "estado": "referencia_inconsistente"}
    ev = A.eventos_de_perdida(ref, cur)
    suj = [e for e in ev if e["inicio_oracion"] and e["continua"]]
    arbol = construir_arbol(cur, doc_id)
    rangos = A.rangos_de_linea_subnumeral(arbol, cur)
    f = frag[frag.doc_id == doc_id].sort_values("char_start")
    starts, ends = f.char_start.tolist(), f.char_end.tolist()
    cand = f.candidato.fillna(False).tolist()
    f_dec = _fragmentos_solapados(starts, ends, rangos)
    f_perd = _fragmentos_que_contienen(starts, ends, [e["offset_cur"] for e in ev])
    f_suj = _fragmentos_que_contienen(starts, ends, [e["offset_cur"] for e in suj])
    n = lambda s: len(s)
    nc = lambda s: sum(1 for i in s if cand[i])
    return {"doc_id": doc_id, "estado": "ok", "n_fragmentos": len(starts), "n_candidatos": sum(cand),
            "n_subnumerales": len(rangos), "frag_decimal": n(f_dec), "cand_decimal": nc(f_dec),
            "n_eventos": len(ev), "palabras_perdidas": sum(len(e["palabras"]) for e in ev), "n_eventos_sujeto": len(suj),
            "claves_cuerpo": len(cls["cuerpo"]), "frag_perdida": n(f_perd), "cand_perdida": nc(f_perd),
            "frag_sujeto": n(f_suj), "cand_sujeto": nc(f_suj)}


def numeracion_decimal_todos(inv: pd.DataFrame, frag: pd.DataFrame, dir_textos: Path) -> pd.DataFrame:
    """Numeración decimal en TODOS los documentos con texto limpio (también los de OCR): no depende de la caché de extracción."""
    filas = []
    for r in inv.itertuples():
        ruta = dir_textos / f"{r.doc_id}.txt"
        if not ruta.exists():
            continue
        texto = ruta.read_text(encoding="utf-8")
        rangos = A.rangos_de_linea_subnumeral(construir_arbol(texto, r.doc_id), texto)
        f = frag[frag.doc_id == r.doc_id].sort_values("char_start")
        starts, ends = f.char_start.tolist(), f.char_end.tolist()
        hit = _fragmentos_solapados(starts, ends, rangos)
        cand = f.candidato.fillna(False).tolist()
        filas.append({"doc_id": r.doc_id, "split": r.split, "n_subnumerales": len(rangos), "n_fragmentos": len(starts),
                      "frag_decimal": len(hit), "cand_decimal": sum(1 for i in hit if cand[i])})
    return pd.DataFrame(filas)


def resumen_decimal(dec: pd.DataFrame) -> pd.DataFrame:
    d = dec.groupby("split", dropna=False).agg(
        docs=("doc_id", "size"), docs_decimal=("n_subnumerales", lambda s: int((s > 0).sum())), subnumerales=("n_subnumerales", "sum"),
        fragmentos=("n_fragmentos", "sum"), frag_decimal=("frag_decimal", "sum"), cand_decimal=("cand_decimal", "sum"))
    d.loc["TOTAL"] = d.sum()
    d["pct_docs"] = (100 * d.docs_decimal / d.docs).round(1)
    d["pct_frag"] = (100 * d.frag_decimal / d.fragmentos).round(2)
    return d


def resumen_por_split(x: pd.DataFrame, inv: pd.DataFrame) -> pd.DataFrame:
    ok = x[x.estado == "ok"].merge(inv[["doc_id", "split"]], on="doc_id")
    g = ok.groupby("split").agg(
        docs=("doc_id", "size"), fragmentos=("n_fragmentos", "sum"), candidatos=("n_candidatos", "sum"),
        docs_decimal=("n_subnumerales", lambda s: int((s > 0).sum())), subnumerales=("n_subnumerales", "sum"),
        frag_decimal=("frag_decimal", "sum"), cand_decimal=("cand_decimal", "sum"),
        docs_con_perdida=("n_eventos", lambda s: int((s > 0).sum())), palabras_perdidas=("palabras_perdidas", "sum"),
        frag_con_perdida=("frag_perdida", "sum"), cand_con_perdida=("cand_perdida", "sum"),
        docs_perdida_sujeto=("n_eventos_sujeto", lambda s: int((s > 0).sum())),
        frag_perdida_sujeto=("frag_sujeto", "sum"), cand_perdida_sujeto=("cand_sujeto", "sum"))
    g["pct_frag_decimal"] = (100 * g.frag_decimal / g.fragmentos).round(2)
    g["pct_frag_perdida"] = (100 * g.frag_con_perdida / g.fragmentos).round(2)
    g["pct_frag_perdida_sujeto"] = (100 * g.frag_perdida_sujeto / g.fragmentos).round(2)
    g["pct_docs_perdida_sujeto"] = (100 * g.docs_perdida_sujeto / g.docs).round(1)
    return g


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--salida", type=Path, default=RAIZ / "experiments" / "segmentacion" / "auditoria")
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    autorizar_test("data/interim/{textos,cache_extraccion} y fragmentos.parquet (solo offsets): auditoría de numeración decimal y pérdida de palabras, "
                   "solo conteos", "fase1_inventario")
    inv = pd.read_parquet(RAIZ / "data" / "interim" / "inventario_docs.parquet")
    inv = inv[inv.doc_id.notna()]
    frag = pq.read_table(RAIZ / "data" / "interim" / "fragmentos.parquet",
                         columns=["doc_id", "char_start", "char_end", "candidato"]).to_pandas()
    filas = []
    for i, r in enumerate(inv.itertuples(), start=1):
        try:
            filas.append(auditar_documento(r.doc_id, r.sha256, frag, RAIZ / "data" / "interim" / "textos"))
        except Exception as e:                                                # un documento raro no debe tumbar el reporte
            filas.append({"doc_id": r.doc_id, "estado": f"error:{type(e).__name__}"})
        if i % 100 == 0:
            print(f"  {i}/{len(inv)}", flush=True)
    x = pd.DataFrame(filas)
    x.merge(inv[["doc_id", "split"]], on="doc_id").to_csv(a.salida / "auditoria_por_doc.csv", index=False, encoding="utf-8")
    res = resumen_por_split(x, inv)
    res.to_csv(a.salida / "auditoria_por_split.csv", encoding="utf-8")
    est = x.merge(inv[["doc_id", "split"]], on="doc_id").groupby(["split", "estado"]).size().unstack(fill_value=0)
    est.to_csv(a.salida / "auditoria_estados_por_split.csv", encoding="utf-8")
    dec = numeracion_decimal_todos(inv, frag, RAIZ / "data" / "interim" / "textos")
    dec.to_csv(a.salida / "numeracion_decimal_por_doc.csv", index=False, encoding="utf-8")
    dres = resumen_decimal(dec)
    dres.to_csv(a.salida / "numeracion_decimal_por_split.csv", encoding="utf-8")
    print("\nNumeración decimal, TODOS los documentos con texto (también OCR), solo conteos:")
    print(dres.to_string())
    print("\nEstado de los documentos por split (solo 'ok' entra en los porcentajes):")
    print(est.to_string())
    print("\nResumen por split (solo conteos):")
    print(res.T.to_string())


if __name__ == "__main__":
    main()
