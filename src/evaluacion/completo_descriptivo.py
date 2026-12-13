"""«Completo» por brazo: métrica DESCRIPTIVA declarada (decisión de la investigadora, 2026-11-20, después de la corrida de la puerta 3).

Proporción de fragmentos en los que el brazo acierta TODO lo evaluable (criterio `completo` de `src.eval.comparacion`: extracción y, si el gold es «sí» con tipo, el conjunto de tipos), con IC 95 % por documento
(remuestreo de documentos completos, 2000 réplicas, percentil, semilla 42: el mismo método de las demás métricas). Un fragmento sin predicción cuenta como error. Se calcula en los conjuntos principal, unánimes y gold experto
desde las predicciones y el gold YA guardados de la puerta 3; no abre texto, no llama a ninguna API y no modifica `resultados_finales.json` ni su manifiesto (la salida va a otra carpeta, con su propio manifiesto).
No entra en la familia de Holm: es descriptiva (los contrastes de Holm que usan el criterio `completo` siguen siendo los 10 de la puerta 3).
Lee etiquetas del gold congelado: pasa por `src.guard` con el propósito `analisis_post_eval` (solo etiquetas, nunca texto; la corrida del 2026-11-20 23:42:32 usó `eval_final` porque ese propósito aún no existía).

Uso:  python -m src.evaluacion.completo_descriptivo --gold-final G --unanimes U --gold-experto E --predicciones CARPETA --salida SALIDA
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .. import guard
from ..banco.corrida import SIN_PREDICCION
from ..eval import comparacion as cmp
from ..eval.metricas_aprobado import _ic_media
from . import evaluacion_final as ef

PROPOSITO = "analisis_post_eval"
NOTA = ("Métrica descriptiva declarada (2026-11-20, posterior a la corrida): proporción de fragmentos con acierto completo (extracción y, si aplica, conjunto de tipos); IC 95 % por documento (2000 réplicas, semilla 42). "
        "No entra en la familia de Holm. Un fragmento sin predicción cuenta como error.")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def completo_por_brazo(gold: dict, docs: dict, predicciones: dict, n_boot: int = 2000, semilla: int = 42) -> dict:
    ids = sorted(gold)
    g = [gold[i] for i in ids]
    grupos = [docs[i] for i in ids]
    out = {"n_fragmentos": len(ids), "n_documentos": len(set(grupos)), "brazos": {}}
    for b, p in predicciones.items():
        a = cmp.aciertos(g, [p.get(i, SIN_PREDICCION) for i in ids], "completo")
        valores = np.array([1.0 if x else 0.0 for x in a])
        media, lo, hi = _ic_media(valores, grupos, n_boot, semilla)
        out["brazos"][b] = {"aciertos": int(valores.sum()), "completo": round(float(media), 12), "ic95_lo": round(float(lo), 12), "ic95_hi": round(float(hi), 12)}
    return out


def correr(gold_final: Path, unanimes: Path, gold_experto: Path, predicciones: Path, salida: Path, n_boot: int = 2000, semilla: int = 42) -> dict:
    guard.autorizar_test("«completo» por brazo (descriptivo, declarado): etiquetas del gold congelado ya usadas en la puerta 3; sin texto, sin API", PROPOSITO, gold=True)
    gold, docs = ef._leer_gold(gold_final)
    experto, docs_e = ef._leer_gold(gold_experto)
    if set(experto) != set(gold):
        raise ef.EvaluacionNoAutorizada("el gold experto debe tener los mismos fragmentos que el gold principal")
    ids_un = ef._ids_unanimes(unanimes, gold_final)
    pred, _ = ef._leer_predicciones(predicciones)
    if not pred:
        raise ef.EvaluacionNoAutorizada("no hay predicciones en la carpeta")
    res = {"nota": NOTA, "principal": completo_por_brazo(gold, docs, pred, n_boot, semilla),
           "sensibilidad_unanimes": completo_por_brazo({i: gold[i] for i in ids_un}, {i: docs[i] for i in ids_un}, pred, n_boot, semilla),
           "gold_experto": completo_por_brazo(experto, docs_e, pred, n_boot, semilla)}
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "completo_descriptivo.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(salida / "completo_descriptivo.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["conjunto", "n_fragmentos", "brazo", "aciertos", "completo", "ic95_lo", "ic95_hi"])
        for c in ("principal", "sensibilidad_unanimes", "gold_experto"):
            for b, v in res[c]["brazos"].items():
                w.writerow([c, res[c]["n_fragmentos"], b, v["aciertos"], v["completo"], v["ic95_lo"], v["ic95_hi"]])
    man = {n: _sha((salida / n).read_bytes()) for n in ("completo_descriptivo.json", "completo_descriptivo.csv")}
    (salida / "MANIFEST_completo_descriptivo.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return {"resultado": res, "manifest": man}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("gold-final", "unanimes", "gold-experto", "predicciones", "salida"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    try:
        r = correr(a.gold_final, a.unanimes, a.gold_experto, a.predicciones, a.salida, n_boot=a.n_boot)
    except ef.EvaluacionNoAutorizada as e:
        print("NO CALCULADO:", e, file=sys.stderr)
        return 2
    print(json.dumps({c: {b: (v["completo"], v["ic95_lo"], v["ic95_hi"]) for b, v in r["resultado"][c]["brazos"].items()} for c in ("principal", "sensibilidad_unanimes", "gold_experto")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
