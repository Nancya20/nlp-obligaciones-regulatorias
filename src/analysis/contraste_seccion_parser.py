"""Contraste B: la sección de cada fragmento según el parser jerárquico frente a la frontera resolutiva corregida (A, `fronteras_resolutivas.json`).

B = el primer «Artículo 1 / Primero / Único» del propio acto según el parser jerárquico (que maneja rótulos sueltos y distingue citas): lo anterior es preámbulo.
El `seccion_acto` de los nodos del parser NO sirve como B: en los mismos documentos tiene el mismo fallo de cierre que el segmentador (los artículos del acto quedan como considerandos), porque las dos
piezas comparten la expresión de la fórmula. B detecta el inicio del articulado sin pasar por la fórmula, así que sí es un contraste útil de A, en particular de las fórmulas falsas.

Acceso a test (autorizado, 2026-11-09): lo hace solo el código; no imprime ni guarda texto; produce posiciones y conteos por documento. Cada corrida queda en `reports/test_access.log`.
Uso:  python -m src.analysis.contraste_seccion_parser [--interim data/interim_v2]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .. import guard
from ..segmentacion_jerarquica.parser import construir_arbol

RAIZ = Path(__file__).resolve().parents[2]


def frontera_parser(texto: str, doc_id: str) -> int | None:
    """Desplazamiento de carácter del primer «Artículo 1 / Primero / Único» según el parser, o None si no hay."""
    arbol = construir_arbol(texto, doc_id, None)
    posiciones = [n.char_start for n in arbol.recorrer()
                  if n.nivel == "articulo" and n.tipo_unidad == "articulo" and str(n.etiqueta).strip().upper().replace("Ú", "U") in {"1", "PRIMERO", "PRIMERA", "UNICO", "UNICA"}]
    return min(posiciones) if posiciones else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--interim", type=Path, default=RAIZ / "data" / "interim_v2")
    a = ap.parse_args(argv)
    guard.autorizar_test(f"{a.interim.name}: contraste de la frontera resolutiva con el parser jerarquico por documento (solo posiciones y conteos; el codigo no imprime ni guarda texto)", "fase1_inventario")
    fr = pd.read_parquet(a.interim / "fragmentos.parquet", columns=["frag_id", "doc_id", "split", "char_start", "candidato"])
    A = json.loads((a.interim / "fronteras_resolutivas.json").read_text(encoding="utf-8"))
    B: dict[str, int | None] = {}
    for doc in fr.doc_id.unique():
        texto = (a.interim / "textos" / f"{doc}.txt").read_text(encoding="utf-8")
        B[doc] = frontera_parser(texto, doc)
    fr["A"] = fr.doc_id.map(lambda d: A[d]["char"]).astype("float64")
    fr["B"] = fr.doc_id.map(B).astype("float64")
    ambos = fr.A.notna() & fr.B.notna()
    fr["cons_A"] = fr.char_start < fr.A
    fr["cons_B"] = fr.char_start < fr.B
    fr["difiere"] = ambos & (fr.cons_A != fr.cons_B)
    docs = fr.groupby("doc_id").agg(split=("split", "first"), n=("frag_id", "size"), difiere=("difiere", "sum"), A=("A", "first"), B=("B", "first"))
    docs["articulo_1_antes_de_la_formula"] = docs.B < docs.A
    docs["estado"] = docs.apply(lambda r: "ambos" if pd.notna(r.A) and pd.notna(r.B) else "solo_A" if pd.notna(r.A) else "solo_B" if pd.notna(r.B) else "ninguno", axis=1)
    por_split = {}
    for sp, g in docs.groupby("split"):
        f = fr[fr.split == sp]
        con = f[f.A.notna() & f.B.notna()]
        por_split[sp] = {"documentos": int(len(g)), "estados": g.estado.value_counts().to_dict(), "fragmentos_con_A_y_B": int(len(con)),
                         "fragmentos_que_difieren": int(con.difiere.sum()), "proporcion_que_difiere": float(con.difiere.mean()) if len(con) else None,
                         "documentos_con_mas_de_2pct_que_difieren": int(((g.difiere / g.n) > 0.02).sum()),
                         "documentos_con_articulo_1_antes_de_la_formula": int(g.articulo_1_antes_de_la_formula.sum())}
    salida = {"por_split": por_split, "total_fragmentos_con_A_y_B": int(ambos.sum()), "total_que_difieren": int(fr.difiere.sum())}
    fr["confiable"] = ambos & ~fr.difiere  # A y B coinciden en la seccion del fragmento (consider/dispositivo)
    fr[["frag_id", "doc_id", "split", "A", "B", "confiable"]].to_parquet(a.interim / "seccion_AB_por_fragmento.parquet", index=False)
    docs.drop(columns=["A", "B"]).to_csv(a.interim / "contraste_seccion_parser_por_documento.csv")
    (a.interim / "contraste_seccion_parser.json").write_text(json.dumps(salida, ensure_ascii=False, indent=1, default=int), encoding="utf-8")
    print(json.dumps(salida, ensure_ascii=False, indent=1, default=int))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
