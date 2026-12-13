"""Bloque A de las observaciones del tutor con etiquetas y predicciones YA guardadas (2026-11-24): métrica integral, diferencias de los diez contrastes con bootstrap por documento, potencia, H2 y
distribución de clases del post-corte. Secundario y descriptivo, fuera de la familia de Holm; no cambia ninguna hipótesis ni el gold congelado.

Método y criterio registrados ANTES de calcular en `docs/decisiones/plan_analisis_estadistico.md` (historial, 2026-11-24 11:09) y en su bitácora. Por el guardián con el propósito `analisis_post_eval`
(solo etiquetas y predicciones guardadas; sin texto, sin API, sin predicciones nuevas). Por pantalla y en el JSON solo conteos y cifras agregadas (ni frag_id ni doc_id).

  - Métrica integral: acierto = extracción correcta Y, si el gold es «sí» con tipo, el conjunto EXACTO de pares (tipo, destinatario) igual al de la predicción (destinatario vacío = «vacio»); los «sí» sin
    tipo cuentan solo en extracción; una predicción faltante cuenta como «no». Proporción de aciertos por sistema con IC 95 % por documento (2000 réplicas, semilla 42, `metricas_aprobado._ic_media`).
  - Diferencias: para cada contraste de la familia registrada (mismos sistemas y criterio de acierto), (aciertos del primero − aciertos del segundo)/n con IC 95 % percentil por documento. Lectura: «el IC
    excluye 0» o «incluye 0»; la decisión de Holm sigue siendo la del McNemar registrado.
  - Potencia: con las discordancias observadas (b + c), diferencia mínima detectable = (2k − (b + c))/n con k la menor cantidad de discordancias a favor de un lado con la que el McNemar exacto bilateral
    rechaza (p <= alfa), con alfa = 0,05 y con alfa/10 (primer paso de Holm).
  - H2: el contraste `H2:mejorE_vs_mejorR_tipo` (criterio tipo, solo obligaciones con tipo) con su IC por documento; no se hace prueba de no inferioridad (no se fijó un margen previo).
  - Post-corte: conteos de es_obligacion, tipo y destinatario del gold post-corte (`cierre_pendientes.eda_gold`).

Uso:  python -m src.evaluacion.analisis_tutor --gold-final G --predicciones CARPETA --resultados resultados_finales.json --gold-post-corte GPC --salida DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np

from .. import guard
from ..banco.corrida import SIN_PREDICCION
from ..eval import comparacion as cmp
from ..eval.metricas_aprobado import _ic_media, normalizar
from . import cierre_pendientes as cp
from . import evaluacion_final as ef

PROPOSITO = "analisis_post_eval"
ALFA = 0.05


def acierto_integral(gold, pred) -> bool:
    g, p = normalizar(gold, gold=True), normalizar(pred)
    es_ok = (p["es"] == "si") == (g["es"] == "si")
    if g["es"] != "si" or g.get("sin_tipo"):
        return es_ok
    return bool(es_ok and p["es"] == "si" and p["pares"] == g["pares"])


def p_mcnemar(k: int, d: int) -> float:
    """p bilateral exacto del McNemar con k discordancias a favor de un lado de d (binomial 0,5)."""
    if d == 0:
        return 1.0
    mayor = max(k, d - k)
    return min(1.0, 2 * sum(comb(d, i) for i in range(mayor, d + 1)) / 2 ** d)


def diferencia_minima_detectable(d: int, n: int, alfa: float) -> dict:
    """Menor (2k − d)/n con la que el McNemar exacto con d discordancias rechazaría a `alfa`; None si ni con todas las discordancias de un lado."""
    for k in range(d // 2 + 1, d + 1):
        if p_mcnemar(k, d) <= alfa:
            return {"discordancias_a_favor": k, "diferencia": round((2 * k - d) / n, 12)}
    return {"discordancias_a_favor": None, "diferencia": None}


def contrastes_con_bootstrap(gold: dict, docs: dict, predicciones: dict, seleccion: dict, n_boot: int = 2000, semilla: int = 42) -> list[dict]:
    ids = sorted(gold)
    g = [gold[i] for i in ids]
    grupos = [docs[i] for i in ids]
    P = {b: [p.get(i, SIN_PREDICCION) for i in ids] for b, p in predicciones.items()}
    contrastes, _ = cmp.familia_de_contrastes(list(P), seleccion)
    out = []
    for c in contrastes:
        a = cmp.aciertos(g, P[c["a"]], c["criterio"])
        b = cmp.aciertos(g, P[c["b"]], c["criterio"])
        idx = [i for i, (x, y) in enumerate(zip(a, b)) if x is not None and y is not None]
        d = np.array([float(a[i]) - float(b[i]) for i in idx])
        bb, cc, n = int((d > 0).sum()), int((d < 0).sum()), len(idx)
        media, lo, hi = _ic_media(d, [grupos[i] for i in idx], n_boot, semilla)
        out.append({"id": c["id"], "hipotesis": c["hipotesis"], "a": c["a"], "b": c["b"], "criterio": c["criterio"], "n": n, "b_a_acierta_b_falla": bb, "c_a_falla_b_acierta": cc,
                    "diferencia": round(float(media), 12), "ic95_lo": round(float(lo), 12), "ic95_hi": round(float(hi), 12), "ic_excluye_cero": bool(lo > 0 or hi < 0),
                    "diferencia_minima_detectable_alfa_005": diferencia_minima_detectable(bb + cc, n, ALFA), "diferencia_minima_detectable_alfa_holm_primer_paso": diferencia_minima_detectable(bb + cc, n, ALFA / 10),
                    "p_mcnemar_exacto": round(p_mcnemar(max(bb, cc), bb + cc), 12)})
    return out


def integral_por_sistema(gold: dict, docs: dict, predicciones: dict, n_boot: int = 2000, semilla: int = 42) -> dict:
    ids = sorted(gold)
    grupos = [docs[i] for i in ids]
    out = {}
    for b, p in predicciones.items():
        v = np.array([float(acierto_integral(gold[i], p.get(i, SIN_PREDICCION))) for i in ids])
        media, lo, hi = _ic_media(v, grupos, n_boot, semilla)
        out[b] = {"aciertos": int(v.sum()), "n": len(ids), "proporcion": round(float(media), 12), "ic95_lo": round(float(lo), 12), "ic95_hi": round(float(hi), 12)}
    return out


def analizar(gold: dict, docs: dict, predicciones: dict, seleccion: dict, gold_pc: dict | None = None, docs_pc: dict | None = None, n_boot: int = 2000, semilla: int = 42) -> dict:
    res = {"n_boot": n_boot, "semilla": semilla, "integral": integral_por_sistema(gold, docs, predicciones, n_boot, semilla),
           "contrastes": contrastes_con_bootstrap(gold, docs, predicciones, seleccion, n_boot, semilla)}
    res["h2"] = next((c for c in res["contrastes"] if c["hipotesis"] == "H2"), None)
    if gold_pc is not None:
        res["post_corte"] = cp.eda_gold(gold_pc, docs_pc)
    res["nota"] = "secundario y descriptivo; fuera de la familia de Holm; sin prueba de no inferioridad (no se fijó un margen previo); solo cifras agregadas"
    return res


def correr(gold_final: Path, predicciones: Path, resultados: Path, gold_post_corte: Path | None, salida: Path, n_boot: int = 2000, semilla: int = 42) -> dict:
    guard.autorizar_test("bloque A de las observaciones del tutor: metrica integral, diferencias con bootstrap por documento, potencia, H2 y clases del post-corte (secundario y descriptivo): etiquetas del gold y predicciones ya guardadas; sin texto, sin API", PROPOSITO, gold=True)
    gold, docs = ef._leer_gold(gold_final)
    pred, _ = ef._leer_predicciones(predicciones)
    sel = json.loads(Path(resultados).read_text(encoding="utf-8"))["seleccion"]
    gpc, dpc = ef._leer_gold(gold_post_corte) if gold_post_corte else (None, None)
    res = analizar(gold, docs, pred, sel, gpc, dpc, n_boot, semilla)
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "analisis_tutor.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("gold-final", "predicciones", "resultados", "salida"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--gold-post-corte", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=42)
    a = ap.parse_args(argv)
    try:
        r = correr(a.gold_final, a.predicciones, a.resultados, a.gold_post_corte, a.salida, a.n_boot, a.semilla)
    except (ef.EvaluacionNoAutorizada, guard.TestAccessError) as e:
        print("NO CALCULADO:", e, file=sys.stderr)
        return 2
    print(json.dumps({"sistemas": len(r["integral"]), "contrastes": len(r["contrastes"]), "h2_ic_excluye_cero": (r["h2"] or {}).get("ic_excluye_cero")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
