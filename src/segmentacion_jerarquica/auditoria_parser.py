"""Cuentas del corpus para los hallazgos de corte del parser: numeración decimal (dos casos), citas tomadas como artículos y secciones de disposiciones.

Solo conteos por documento y por split; no imprime texto de documentos de test (los ejemplos de citas se limitan a documentos de desarrollo).
Uso: python -m src.segmentacion_jerarquica.auditoria_parser [--salida experiments/segmentacion/auditoria]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ..guard import autorizar_test
from .citas import es_cita_de_articulo
from .parser import construir_arbol

RAIZ = Path(__file__).resolve().parents[2]
DESARROLLO = ("train", "val", "aux_train")


def contar_documento(doc_id: str, texto: str) -> dict:
    a = construir_arbol(texto, doc_id, distinguir_citas=False)          # sin la regla de citas
    b = construir_arbol(texto, doc_id)                                  # con la regla (por defecto)
    num_pref = [n for n in a.recorrer() if n.nivel == "numeral" and "numeral_con_prefijo" in n.banderas]
    subs = [n for n in a.recorrer() if n.nivel == "subnumeral"]
    arts_a = [n for n in a.articulos() if n.tipo_unidad == "articulo"]
    inicios_b = {n.char_start for n in b.articulos() if n.tipo_unidad == "articulo"}       # por posición: dos artículos con el mismo número comparten id (~2)
    citas_nodos = [n for n in arts_a if n.char_start not in inicios_b]
    citas = [n.id for n in citas_nodos]
    ids_a = {n.id for n in arts_a}
    disp = [n for n in a.articulos() if n.tipo_unidad == "disposicion"]
    ejemplos = []
    lineas = texto.split("\n")
    for n in citas_nodos[:3]:
        ini = texto.rfind("\n", 0, n.estructura[0][0] if n.estructura else (n.spans[0][0] if n.spans else 0)) + 1
        k = texto.count("\n", 0, ini)
        previa = lineas[k - 1] if k > 0 else None
        ejemplos.append({"linea": lineas[k][:90], "previa": (previa or "")[-50:],
                         "razones": es_cita_de_articulo(lineas[k], previa, None)[1]})
    return {"doc_id": doc_id, "n_subnumerales": len(subs), "n_numerales_con_prefijo": len(num_pref),
            "n_citas_detectadas": len(citas), "n_articulos": len(ids_a), "n_disposiciones": len(disp),
            "disposiciones_con_seccion": sum(1 for n in disp if n.contexto.get("disposiciones")),
            "secciones": sorted({n.contexto.get("disposiciones", "?") for n in disp}),
            "n_cierre_posible": sum("posible_cierre_de_articulo" in n.banderas for n in a.nodos.values()),
            "ejemplos": ejemplos}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--salida", type=Path, default=RAIZ / "experiments" / "segmentacion" / "auditoria")
    a = ap.parse_args()
    a.salida.mkdir(parents=True, exist_ok=True)
    autorizar_test("data/interim/textos (todos): cuentas de numeración decimal, citas y disposiciones del parser; solo conteos", "fase1_inventario")
    inv = pd.read_parquet(RAIZ / "data" / "interim" / "inventario_docs.parquet")
    inv = inv[inv.doc_id.notna()]
    filas = []
    for r in inv.itertuples():
        ruta = RAIZ / "data" / "interim" / "textos" / f"{r.doc_id}.txt"
        if not ruta.exists():
            continue
        f = contar_documento(r.doc_id, ruta.read_text(encoding="utf-8"))
        f["split"] = r.split
        if r.split not in DESARROLLO:
            f["ejemplos"] = []                      # nunca se guardan líneas de documentos de test ni de otros splits protegidos
        filas.append(f)
    x = pd.DataFrame(filas)
    x.drop(columns=["ejemplos"]).to_csv(a.salida / "parser_cuentas_por_doc.csv", index=False, encoding="utf-8")
    (a.salida / "citas_ejemplos_desarrollo.json").write_text(
        json.dumps([{"doc_id": f["doc_id"], "split": f["split"], "ejemplos": f["ejemplos"]} for f in filas if f["ejemplos"]], ensure_ascii=False, indent=1),
        encoding="utf-8")
    g = x.groupby("split", dropna=False).agg(
        docs=("doc_id", "size"),
        docs_subnumeral=("n_subnumerales", lambda s: int((s > 0).sum())), subnumerales=("n_subnumerales", "sum"),
        docs_numeral_prefijo=("n_numerales_con_prefijo", lambda s: int((s > 0).sum())), numerales_prefijo=("n_numerales_con_prefijo", "sum"),
        docs_con_citas=("n_citas_detectadas", lambda s: int((s > 0).sum())), citas=("n_citas_detectadas", "sum"), articulos=("n_articulos", "sum"),
        docs_con_disposiciones=("n_disposiciones", lambda s: int((s > 0).sum())), disposiciones=("n_disposiciones", "sum"),
        disposiciones_con_seccion=("disposiciones_con_seccion", "sum"), nodos_cierre_posible=("n_cierre_posible", "sum"))
    g.loc["TOTAL"] = g.sum()
    g.to_csv(a.salida / "parser_cuentas_por_split.csv", encoding="utf-8")
    both = x[(x.n_subnumerales > 0) & (x.n_numerales_con_prefijo > 0)]
    print(g.T.to_string())
    print("\ndocumentos con ambos casos:", len(both), "| con algún caso decimal:", int(((x.n_subnumerales > 0) | (x.n_numerales_con_prefijo > 0)).sum()), "de", len(x))


if __name__ == "__main__":
    main()
