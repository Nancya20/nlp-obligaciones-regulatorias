"""Robustez de H3 frente a la dependencia documental (análisis secundario y descriptivo; 2026-11-23). Método y criterio registrados ANTES de calcularlo en `docs/decisiones/plan_analisis_estadistico.md`
(historial, 2026-11-23 22:22) y en su bitácora.

Bootstrap por documento (documentos completos con reposición, 2000 réplicas, semilla 42, el mismo remuestreo que `metricas_aprobado._ic_media`) de la diferencia de aciertos en la extracción entre dos sistemas
(por defecto R-gpt y E-robertalex, el mejor RAG y el mejor codificador): (aciertos del primero − aciertos del segundo) / fragmentos = (b − c) / n. IC 95 % percentil.
Criterio (fijado antes de ver el resultado): si el IC excluye 0, «H3 es robusta a la dependencia documental»; si lo incluye, «H3 no es robusta». No es un contraste nuevo ni entra a la familia de Holm.
Solo etiquetas y predicciones ya guardadas, por el guardián con el propósito `analisis_post_eval`; sin texto, sin API, sin entrenar ni predecir. Por pantalla y en el JSON solo conteos (la distribución por documento
va ordenada, sin nombres).

Uso:  python -m src.evaluacion.robustez_documental --gold-final G --predicciones CARPETA --salida DIR [--brazo-a R-gpt --brazo-b E-robertalex --n-boot 2000 --semilla 42]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import guard
from ..banco.corrida import SIN_PREDICCION
from ..eval import comparacion as cmp
from ..eval.metricas_aprobado import _ic_media
from . import evaluacion_final as ef

PROPOSITO = "analisis_post_eval"


def robustez(gold: dict, docs: dict, pred_a: dict, pred_b: dict, *, criterio: str = "extraccion", n_boot: int = 2000, semilla: int = 42) -> dict:
    ids = sorted(gold)
    a = np.array([bool(cmp.acierto(gold[i], pred_a.get(i, SIN_PREDICCION), criterio)) for i in ids], dtype=float)
    b = np.array([bool(cmp.acierto(gold[i], pred_b.get(i, SIN_PREDICCION), criterio)) for i in ids], dtype=float)
    d = a - b
    grupos = [docs[i] for i in ids]
    media, lo, hi = _ic_media(d, grupos, n_boot, semilla)
    por_doc = defaultdict(lambda: [0, 0, 0])
    for g, x in zip(grupos, d):
        por_doc[g][0] += 1
        por_doc[g][1] += int(x > 0)
        por_doc[g][2] += int(x < 0)
    dist = sorted(([int(n), int(bb), int(cc)] for n, bb, cc in por_doc.values()), key=lambda x: (-(x[1] - x[2]), -x[0]))
    excluye = bool(lo > 0 or hi < 0)
    return {"criterio_de_acierto": criterio, "n_fragmentos": len(ids), "n_documentos": len(por_doc), "b": int((d > 0).sum()), "c": int((d < 0).sum()),
            "diferencia": round(float(media), 4), "ic95_lo": round(float(lo), 4), "ic95_hi": round(float(hi), 4), "n_boot": n_boot, "semilla": semilla,
            "ic_excluye_cero": excluye,
            "lectura": "H3 es robusta a la dependencia documental" if excluye else "H3 no es robusta a la dependencia documental",
            "salvedad": "con pocos documentos el bootstrap por documento es aproximado",
            "documentos_n_b_c_ordenados_por_b_menos_c": dist}


def correr(gold_final: Path, predicciones: Path, salida: Path, brazo_a: str = "R-gpt", brazo_b: str = "E-robertalex", n_boot: int = 2000, semilla: int = 42) -> dict:
    guard.autorizar_test("robustez de H3 frente a la dependencia documental (bootstrap por documento de la diferencia de aciertos; secundario y descriptivo): etiquetas del gold y predicciones ya guardadas; sin texto, sin API", PROPOSITO, gold=True)
    gold, docs = ef._leer_gold(gold_final)
    pred, _ = ef._leer_predicciones(predicciones)
    for b in (brazo_a, brazo_b):
        if b not in pred:
            raise ef.EvaluacionNoAutorizada(f"no hay predicciones del brazo {b}")
    res = {"brazo_a": brazo_a, "brazo_b": brazo_b, **robustez(gold, docs, pred[brazo_a], pred[brazo_b], n_boot=n_boot, semilla=semilla)}
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "robustez_documental_h3.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("gold-final", "predicciones", "salida"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--brazo-a", default="R-gpt")
    ap.add_argument("--brazo-b", default="E-robertalex")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=42)
    a = ap.parse_args(argv)
    try:
        r = correr(a.gold_final, a.predicciones, a.salida, a.brazo_a, a.brazo_b, a.n_boot, a.semilla)
    except (ef.EvaluacionNoAutorizada, guard.TestAccessError) as e:
        print("NO CALCULADO:", e, file=sys.stderr)
        return 2
    print(json.dumps({k: r[k] for k in ("b", "c", "n_documentos", "diferencia", "ic95_lo", "ic95_hi", "lectura")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
