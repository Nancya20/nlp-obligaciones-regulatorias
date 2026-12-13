"""Concentración por documento de las discordancias de un contraste de McNemar (descriptivo, posterior a la evaluación; 2026-11-24).

Pregunta de la autora: ¿en cuántos de los documentos del conjunto de referencia caen las discordancias de H3 (R-gpt frente al mejor codificador, criterio `extraccion`), y qué parte de ellas concentra el documento
con más? Solo etiquetas y predicciones ya guardadas, por el guardián con el propósito `analisis_post_eval`; ningún texto, ninguna métrica nueva ni ningún contraste recalculado (b y c son los del JSON de resultados).
Por pantalla y en el JSON solo conteos: ni `frag_id` ni `doc_id` (la distribución por documento va ordenada de mayor a menor, sin nombres).

Uso:  python -m src.evaluacion.concentracion_discordancias --gold-final G --predicciones CARPETA --salida DIR [--brazo-a R-gpt --brazo-b E-robertalex --criterio extraccion]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from .. import guard
from ..banco.corrida import SIN_PREDICCION
from ..eval import comparacion as cmp
from . import evaluacion_final as ef

PROPOSITO = "analisis_post_eval"


def concentracion(gold: dict, docs: dict, pred_a: dict, pred_b: dict, criterio: str = "extraccion") -> dict:
    """b = A acierta y B falla; c = al revés (la definición de `comparacion.mcnemar_pareado`). Devuelve solo conteos."""
    ba, ca = Counter(), Counter()
    for i in sorted(gold):
        a = cmp.acierto(gold[i], pred_a.get(i, SIN_PREDICCION), criterio)
        b = cmp.acierto(gold[i], pred_b.get(i, SIN_PREDICCION), criterio)
        if a is None or b is None:
            continue
        if a and not b:
            ba[docs[i]] += 1
        elif b and not a:
            ca[docs[i]] += 1
    total = ba + ca
    n_disc = sum(total.values())
    orden = sorted(total.values(), reverse=True)
    n_docs_gold = len(set(docs[i] for i in gold))
    return {"criterio": criterio, "n_fragmentos": len(gold), "n_documentos": n_docs_gold,
            "b": sum(ba.values()), "c": sum(ca.values()), "n_discordancias": n_disc,
            "documentos_con_discordancia": len(total), "documentos_con_b": len(ba), "documentos_con_c": len(ca),
            "maximo_en_un_documento": orden[0] if orden else 0,
            "maximo_pct": round(100 * orden[0] / n_disc, 1) if n_disc else None,
            "tres_documentos_con_mas_pct": round(100 * sum(orden[:3]) / n_disc, 1) if n_disc else None,
            "distribucion_por_documento": orden,
            "maximo_b_en_un_documento": max(ba.values()) if ba else 0, "maximo_c_en_un_documento": max(ca.values()) if ca else 0}


def correr(gold_final: Path, predicciones: Path, salida: Path, brazo_a: str = "R-gpt", brazo_b: str = "E-robertalex", criterio: str = "extraccion") -> dict:
    guard.autorizar_test("concentración por documento de las discordancias de un contraste (descriptivo, posterior a la evaluación): etiquetas del gold y predicciones ya guardadas; sin texto, sin API, sin recalcular métricas", PROPOSITO, gold=True)
    gold, docs = ef._leer_gold(gold_final)
    pred, _ = ef._leer_predicciones(predicciones)
    for b in (brazo_a, brazo_b):
        if b not in pred:
            raise ef.EvaluacionNoAutorizada(f"no hay predicciones del brazo {b}")
    res = {"brazo_a": brazo_a, "brazo_b": brazo_b, **concentracion(gold, docs, pred[brazo_a], pred[brazo_b], criterio),
           "gold_final_sha256": hashlib.sha256(Path(gold_final).read_bytes()).hexdigest(),
           "nota": "descriptivo y posterior a la evaluación; no es un contraste ni una métrica nueva; solo conteos"}
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "concentracion_discordancias.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("gold-final", "predicciones", "salida"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--brazo-a", default="R-gpt")
    ap.add_argument("--brazo-b", default="E-robertalex")
    ap.add_argument("--criterio", default="extraccion", choices=cmp.CRITERIOS)
    a = ap.parse_args(argv)
    try:
        r = correr(a.gold_final, a.predicciones, a.salida, a.brazo_a, a.brazo_b, a.criterio)
    except (ef.EvaluacionNoAutorizada, guard.TestAccessError) as e:
        print("NO CALCULADO:", e, file=sys.stderr)
        return 2
    print(json.dumps({k: r[k] for k in ("b", "c", "n_discordancias", "documentos_con_discordancia", "n_documentos", "maximo_en_un_documento", "maximo_pct")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
