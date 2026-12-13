"""Resultado sobre los fragmentos EVALUABLES en tipo (134 menos los «sí» del gold sin ningún tipo con mayoría), DESCRIPTIVO (petición del tutor, 2026-12-09).

Los fragmentos con gold «sí» y marca `sin_tipo` (4 en el conjunto principal) cuentan en la extracción y se excluyen del eje tipo (`src.eval.comparacion.acierto`).
Este análisis reporta, sobre los fragmentos restantes (130 = 55 «no» + 75 «sí» con tipo), el acierto `completo` y el de `extraccion` por brazo, con IC por documento
(remuestreo de documentos completos, 2000 réplicas, percentil, semilla 42: el mismo método de `completo_descriptivo`). Un fragmento sin predicción cuenta como «no».
No entra en la familia de Holm ni modifica `resultados_finales.json`. Lee etiquetas del gold congelado: pasa por `src.guard` con el propósito `analisis_post_eval`
(solo etiquetas, nunca texto; escribe una línea en `reports/test_access.log`: requiere la aprobación previa de la investigadora).

Uso:  python -m src.evaluacion.evaluables_130 --gold-final G --predicciones CARPETA --salida SALIDA
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .. import guard
from ..banco.corrida import SIN_PREDICCION
from ..eval import comparacion as cmp
from ..eval.metricas_aprobado import _ic_media, normalizar
from . import analisis_tutor as at
from . import evaluacion_final as ef

PROPOSITO = "analisis_post_eval"
NOTA = ("Análisis descriptivo (2026-12-09, a petición del tutor), fuera de la familia de Holm: fragmentos evaluables en tipo (se excluyen los «sí» del gold sin ningún tipo con mayoría, "
        "que solo se evalúan en extracción). Un fragmento sin predicción cuenta como «no».")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def evaluables(gold: dict) -> list[str]:
    """Ids del gold que no son «sí» sin tipo con mayoría."""
    return sorted(i for i, g in gold.items() if not normalizar(g, gold=True).get("sin_tipo"))


def por_brazo(gold: dict, docs: dict, predicciones: dict, n_boot: int = 2000, semilla: int = 42) -> dict:
    ids = evaluables(gold)
    excluidos = sorted(set(gold) - set(ids))
    g = [gold[i] for i in ids]
    grupos = [docs[i] for i in ids]
    out = {"n_fragmentos": len(ids), "n_documentos": len(set(grupos)), "n_excluidos_solo_extraccion": len(excluidos),
           "n_no": sum(1 for x in g if normalizar(x, gold=True)["es"] != "si"), "n_si_con_tipo": sum(1 for x in g if normalizar(x, gold=True)["es"] == "si"), "brazos": {}}
    for b, p in predicciones.items():
        fila = {}
        for crit in ("completo", "integral", "extraccion"):
            if crit == "integral":
                a = [at.acierto_integral(gold[i], p.get(i, SIN_PREDICCION)) for i in ids]
            else:
                a = cmp.aciertos(g, [p.get(i, SIN_PREDICCION) for i in ids], crit)
            v = np.array([1.0 if x else 0.0 for x in a])
            media, lo, hi = _ic_media(v, grupos, n_boot, semilla)
            fila[crit] = {"aciertos": int(v.sum()), "proporcion": round(float(media), 12), "ic95_lo": round(float(lo), 12), "ic95_hi": round(float(hi), 12)}
        out["brazos"][b] = fila
    return out


def correr(gold_final: Path, predicciones: Path, salida: Path, n_boot: int = 2000, semilla: int = 42) -> dict:
    guard.autorizar_test("ajuste 2, observación del tutor: resultados sobre los 130 fragmentos evaluables", PROPOSITO)
    gold, docs = ef._leer_gold(gold_final)
    pred, _ = ef._leer_predicciones(predicciones)
    if not pred:
        raise ef.EvaluacionNoAutorizada("no hay predicciones en la carpeta")
    res = {"nota": NOTA, "evaluables": por_brazo(gold, docs, pred, n_boot, semilla)}
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "evaluables_130.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (salida / "MANIFEST_evaluables_130.json").write_text(json.dumps({"evaluables_130.json": _sha((salida / "evaluables_130.json").read_bytes())}, indent=1), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("gold-final", "predicciones", "salida"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args(argv)
    try:
        r = correr(a.gold_final, a.predicciones, a.salida, n_boot=a.n_boot)
    except ef.EvaluacionNoAutorizada as e:
        print("NO CALCULADO:", e, file=sys.stderr)
        return 2
    print(json.dumps({b: {c: (v[c]["aciertos"], v[c]["proporcion"]) for c in ("completo", "integral", "extraccion")} for b, v in r["evaluables"]["brazos"].items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
