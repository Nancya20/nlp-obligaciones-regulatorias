"""Representatividad de la muestra de evaluación (bloque A, punto a, de las observaciones del tutor; 2026-11-24). Solo METADATOS (columnas sin texto del pool y del MANIFEST de la muestra v4); sin guardián.

Método registrado ANTES de calcular en `docs/decisiones/plan_analisis_estadistico.md` (historial, 2026-11-24 11:09) y en su bitácora. Reconstruye el embudo de selección con las columnas
`doc_id`, `seccion`, `texto_origen`, `heur_modal` y `jerarquia` del pool de la prueba (`pool_gold_telecom.parquet`, sin leer `texto`), el grupo de sección confiable (`seccion_confiable.parquet`) y la revisión
visual de la autora (`reports/ocr_fragmentos_para_revision.csv`); comprueba que las cifras coinciden con el MANIFEST de la muestra v4 y describe: la clase heurística de los 134 del conjunto de referencia
(muestra v4 menos piloto) frente a la del pool filtrado y la de la muestra, y la exclusión por OCR pendiente (clase y jerarquía de los excluidos frente a los retenidos). Descriptivo; se reporta lo que salga.

Uso:  python tools/representatividad_muestra.py --salida representatividad_muestra.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SECCIONES = ("dispositivo", "anexo")


def distribucion(valores) -> dict:
    c = Counter(valores)
    n = sum(c.values())
    return {"n": n, "conteo": dict(sorted(c.items())), "porcentaje": {k: round(100 * v / n, 1) for k, v in sorted(c.items())} if n else {}}


def embudo(pool, grupo_confiable_ids: set, revisados: set) -> dict:
    """`pool`: DataFrame con frag_id, doc_id, seccion, texto_origen, heur_modal, jerarquia (sin texto). Devuelve los pasos y las partes retenida y excluida por OCR."""
    paso1 = pool
    paso2 = pool[pool.frag_id.isin(grupo_confiable_ids) & pool.seccion.isin(SECCIONES)]
    pend = (paso2.texto_origen == "ocr") & ~paso2.frag_id.isin(revisados)
    paso3, excl = paso2[~pend], paso2[pend]
    pasos = {"pool_inicial": (len(paso1), paso1.doc_id.nunique()), "dispositivo_confiable": (len(paso2), paso2.doc_id.nunique()), "sin_ocr_pendiente": (len(paso3), paso3.doc_id.nunique())}
    return {"pasos": {k: {"fragmentos": a, "documentos": b} for k, (a, b) in pasos.items()},
            "clase_heuristica_pool_filtrado": distribucion(paso3.heur_modal.fillna("sin_clase").str.lower()),
            "jerarquia_pool_filtrado": distribucion(paso3.jerarquia),
            "excluidos_por_ocr": {"fragmentos": len(excl), "documentos": excl.doc_id.nunique(), "documentos_lista_fragmentos": dict(sorted(Counter(excl.doc_id).items(), key=lambda x: -x[1])[:0]),
                                  "clase_heuristica": distribucion(excl.heur_modal.fillna("sin_clase").str.lower()), "jerarquia": distribucion(excl.jerarquia),
                                  "fragmentos_por_documento_ordenados": sorted(Counter(excl.doc_id).values(), reverse=True)},
            "retenidos_con_ocr_revisado": int(((paso3.texto_origen == "ocr")).sum())}


def con_manifest(emb: dict, manifest: dict) -> dict:
    """Comprueba el embudo contra el MANIFEST y deriva la clase heurística del conjunto de referencia (muestra − piloto)."""
    f = manifest["conteos_filtro"]
    coincide = (emb["pasos"]["pool_inicial"]["fragmentos"] == f["pool_inicial"] and emb["pasos"]["dispositivo_confiable"]["fragmentos"] == f["dispositivo_confiable"]
                and emb["pasos"]["sin_ocr_pendiente"]["fragmentos"] == f["sin_ocr_pendiente"])
    muestra, piloto = Counter(manifest["por_clase_heuristica"]), Counter(manifest["piloto"]["por_clase_heuristica"])
    gold = {k: muestra[k] - piloto.get(k, 0) for k in muestra}
    asum = lambda c: sum(c.values()) if hasattr(c, 'values') else sum(c)
    assert sum(gold.values()) == manifest["tamano"] - manifest["piloto"]["fragmentos"]
    pct = lambda c: {k: round(100 * v / asum(c.values()), 1) for k, v in sorted(c.items())}
    return {"coincide_con_el_manifest": bool(coincide), "conteos_manifest": f, "documentos_de_la_muestra": manifest["documentos"], "tope_por_documento": manifest["tope_por_documento"], "semilla": manifest["semilla"],
            "muestra_v4": {"n": manifest["tamano"], "clase_heuristica": dict(sorted(muestra.items())), "porcentaje": pct(muestra), "por_jerarquia": manifest["por_jerarquia"], "por_seccion": manifest["por_seccion"]},
            "piloto": {"n": manifest["piloto"]["fragmentos"], "clase_heuristica": dict(sorted(piloto.items()))},
            "conjunto_de_referencia": {"n": sum(gold.values()), "clase_heuristica": dict(sorted(gold.items())), "porcentaje": pct(gold)}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args(argv)
    import pandas as pd
    import pyarrow.parquet as pq
    interim = RAIZ / "data" / "interim_v2"
    cols = ["frag_id", "doc_id", "seccion", "texto_origen", "heur_modal", "jerarquia"]
    pool = pq.read_table(interim / "pool_gold_telecom.parquet", columns=cols).to_pandas()                      # nunca se lee `texto`
    conf = pd.read_parquet(interim / "seccion_confiable.parquet", columns=["frag_id", "grupo"])
    ids_conf = set(conf[conf.grupo.notna()].frag_id)
    rev = pd.read_csv(RAIZ / "reports" / "ocr_fragmentos_para_revision.csv", dtype=str, keep_default_na=False)
    revisados = set(rev.loc[rev.revision_visual_ok.str.strip().str.upper().isin(["SI", "SÍ", "S"]), "frag_id"])
    manifest = json.loads((RAIZ / "data" / "sampling" / "test_telecom_v4_dispositivo" / "MANIFEST.json").read_text(encoding="utf-8"))
    emb = embudo(pool, ids_conf, revisados)
    res = {**emb, **con_manifest(emb, manifest), "nota": "solo metadatos y MANIFEST; sin texto; descriptivo"}
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    a.salida.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"coincide_con_el_manifest": res["coincide_con_el_manifest"], "pasos": res["pasos"], "excluidos_por_ocr": {k: v for k, v in res["excluidos_por_ocr"].items() if k in ("fragmentos", "documentos")},
                      "conjunto_de_referencia": res["conjunto_de_referencia"]["clase_heuristica"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
