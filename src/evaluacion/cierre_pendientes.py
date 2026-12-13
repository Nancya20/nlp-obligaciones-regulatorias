"""Cierre de pendientes del paper y la tesis desde las predicciones y el gold ya guardados de la puerta 3 (2026-11-21): ETIQUETAS, nunca texto.

Cuatro salidas, todas por el guardián con el propósito `analisis_post_eval` (solo la que lee el gold lo necesita; se pasa por él una sola vez):
  1. `minoria_del_adjudicador.json`: cuántas veces el adjudicador quedó en minoría, por eje, desde `informe_integracion.json` (diagnóstico que ya calculó la integración del gold).
  2. `costos_y_tiempos.json` / `.csv`: costo real por brazo (suma de `costo_usd` de las predicciones), tokens medios por fragmento, latencia media por llamada y tiempo de pared por fragmento (`PREDICCIONES_INFORME.json`).
  3. `matrices_de_confusion.json` / `.csv`: por brazo, matriz de `es_obligacion` (gold sí/no frente a predicción sí/no/sin predicción) y de `tipo` (fragmentos con gold «sí» y tipo; filas: tipo del gold o «varios tipos»; columnas: tipo
     predicho, «varios tipos» o «ninguno»); la precisión y el recall por clase salen de `resultados_finales.json` (que ya los trae con tp/fp/fn) y se copian aquí a `precision_recall_por_clase.csv`.
  4. `errores_para_lectura_<brazo>.csv` en una carpeta PRIVADA: SOLO identificadores y el tipo de error (FP, FN o CONFUSION_TIPO) de los brazos pedidos, para que la investigadora lea los fragmentos y redacte el análisis. Este módulo no abre ningún texto.
Por pantalla solo rutas y conteos de archivos; ninguna distribución de etiquetas del gold.

Uso:  python -m src.evaluacion.cierre_pendientes --gold-final G --predicciones CARPETA --resultados resultados_finales.json --informe-integracion informe_integracion.json
          --salida SALIDA --privado CARPETA_PRIVADA [--brazos-errores R-gpt F-claude]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from .. import guard
from ..banco.corrida import SIN_PREDICCION
from ..eval.metricas_aprobado import normalizar
from . import evaluacion_final as ef

PROPOSITO = "analisis_post_eval"
TIPOS = ("mandato", "prohibicion", "habilitacion")


def _lineas(ruta: Path) -> list[dict]:
    return [json.loads(l) for l in Path(ruta).read_text(encoding="utf-8").splitlines() if l.strip()]


# ------------------------------------------------------------------ 1. minoría del adjudicador
def minoria_del_adjudicador(informe_integracion: Path) -> dict:
    inf = json.loads(Path(informe_integracion).read_text(encoding="utf-8"))
    m = (inf.get("adjudicacion") or {}).get("adjudicador_en_minoria")
    if m is None:
        raise ef.EvaluacionNoAutorizada("el informe de integración no trae adjudicacion.adjudicador_en_minoria")
    return {"fuente": "informe_integracion.json (diagnóstico de la integración del gold)", "por_eje": m}


# ------------------------------------------------------------------ 2. costos y tiempos
def costos_y_tiempos(carpeta_predicciones: Path, informe_predicciones: Path, n_fragmentos: int) -> dict:
    inf = json.loads(Path(informe_predicciones).read_text(encoding="utf-8"))
    out = {}
    for b in ef.BRAZOS:
        ruta = Path(carpeta_predicciones) / f"{b}.jsonl"
        if not ruta.is_file():
            continue
        filas = _lineas(ruta)
        fila = {"n": len(filas), "costo_usd": round(sum(r.get("costo_usd", 0.0) or 0.0 for r in filas), 4), "tiempo_pared_s": inf["tiempos_s"].get(b), "tiempo_pared_s_por_fragmento": None}
        if fila["tiempo_pared_s"] is not None:
            fila["tiempo_pared_s_por_fragmento"] = round(fila["tiempo_pared_s"] / n_fragmentos, 3)
        if filas and "tokens_entrada" in filas[0]:
            n = len(filas)
            fila.update({"tokens_entrada_medios": round(sum(r["tokens_entrada"] for r in filas) / n, 1), "tokens_salida_medios": round(sum(r["tokens_salida"] for r in filas) / n, 1),
                         "latencia_media_por_llamada_s": round(sum(r["latencia_s"] for r in filas) / n, 2), "desde_cache": sum(1 for r in filas if r.get("desde_cache")), "con_reintentos": sum(1 for r in filas if r["intentos"] > 1)})
        out[b] = fila
    out["_total"] = {"costo_usd": round(sum(v["costo_usd"] for k, v in out.items()), 4), "gasto_de_la_corrida_usd": inf.get("gasto_api_usd")}
    return out


# ------------------------------------------------------------------ 3. matrices de confusión
def _es(p) -> str:
    return normalizar(p)["es"]


def _tipo_unico(n: dict) -> str:
    t = sorted(n["tipos"])
    return t[0] if len(t) == 1 else ("varios tipos" if t else "ninguno")


def matrices(gold: dict, predicciones: dict) -> dict:
    out = {}
    for b, p in predicciones.items():
        es = Counter()
        tipo = Counter()
        for i, g in gold.items():
            pr = normalizar(p.get(i, SIN_PREDICCION))
            ng = normalizar(g, gold=True)
            es[(ng["es"], pr["es"])] += 1
            if ng["es"] == "si" and not ng.get("sin_tipo") and ng["tipos"]:
                fila = _tipo_unico(ng)
                col = _tipo_unico(pr) if pr["es"] == "si" else "ninguno"
                tipo[(fila, col)] += 1
        out[b] = {"es_obligacion": {f"{a}|{c}": n for (a, c), n in sorted(es.items())}, "tipo": {f"{a}|{c}": n for (a, c), n in sorted(tipo.items())}}
    return out


def precision_recall_por_clase(resultados: Path) -> list[dict]:
    r = json.loads(Path(resultados).read_text(encoding="utf-8"))
    filas = []
    for b, v in r["brazos"].items():
        for eje in ("es_obligacion", "tipo"):
            for x in v[eje]:
                filas.append({"brazo": b, "eje": eje, "clase": x["clase"], "soporte": x.get("soporte"), "tp": x.get("tp"), "fp": x.get("fp"), "fn": x.get("fn"),
                              "precision": x.get("precision"), "recall": x.get("recall"), "f1": x.get("f1")})
    return filas


# ------------------------------------------------------------------ 3b. análisis exploratorio del gold (EDA, solo etiquetas)
def eda_gold(gold: dict, docs: dict) -> dict:
    """Tamaño y distribución del gold (clase, tipos, destinatarios, cruce tipo × destinatario y fragmentos por documento). Solo conteos: ni texto ni identificadores."""
    import statistics
    es = Counter(g["es_obligacion"] for g in gold.values())
    sin_tipo = sum(1 for g in gold.values() if g["es_obligacion"] == "si" and (g.get("sin_tipo") or not any(p.get("tipo") for p in g.get("pares", []))))
    por_tipo, varios, dest, cruce = Counter(), 0, Counter(), Counter()
    for g in gold.values():
        pares = [p for p in g.get("pares", []) if p.get("tipo")] if g["es_obligacion"] == "si" else []
        tipos = {p["tipo"] for p in pares}
        for t in tipos:
            por_tipo[t] += 1
        varios += len(tipos) > 1
        for p in pares:
            d = p.get("destinatario") or "vacio"
            dest[d] += 1
            cruce[f"{p['tipo']}|{d}"] += 1
    por_doc = sorted(Counter(docs[i] for i in gold).values())
    return {"n_fragmentos": len(gold), "n_documentos": len(set(docs[i] for i in gold)), "es_obligacion": dict(es), "si_sin_tipo": sin_tipo, "fragmentos_por_tipo": dict(sorted(por_tipo.items())),
            "fragmentos_con_varios_tipos": varios, "pares_por_destinatario": dict(sorted(dest.items())), "pares_tipo_x_destinatario": dict(sorted(cruce.items())),
            "fragmentos_por_documento": {"min": por_doc[0], "mediana": statistics.median(por_doc), "max": por_doc[-1]}}


# ------------------------------------------------------------------ 4. lista de errores (solo identificadores)
def errores(gold: dict, docs: dict, predicciones: dict, brazos: list[str]) -> dict[str, list[dict]]:
    out = {}
    for b in brazos:
        if b not in predicciones:
            raise ef.EvaluacionNoAutorizada(f"no hay predicciones del brazo {b}")
        filas = []
        for i in sorted(gold):
            g, raw = normalizar(gold[i], gold=True), predicciones[b].get(i, SIN_PREDICCION)
            p = normalizar(raw)
            sin_pred = p["es"] == SIN_PREDICCION
            pred_si, gold_si = p["es"] == "si", g["es"] == "si"
            if pred_si and not gold_si:
                tipo = "FP"
            elif gold_si and not pred_si:
                tipo = "FN"
            elif gold_si and pred_si and not g.get("sin_tipo") and g["tipos"] and p["tipos"] != g["tipos"]:
                tipo = "CONFUSION_TIPO"
            else:
                continue
            filas.append({"frag_id": i, "doc_id": docs[i], "brazo": b, "tipo_de_error": tipo, "sin_prediccion": "si" if sin_pred else ""})
        out[b] = filas
    return out


def _csv(ruta: Path, filas: list[dict], campos: list[str]) -> None:
    with open(ruta, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos, lineterminator="\n")
        w.writeheader()
        w.writerows(filas)


def correr(gold_final: Path, predicciones: Path, resultados: Path, informe_integracion: Path, salida: Path, privado: Path, brazos_errores: list[str], informe_predicciones: Path | None = None) -> dict:
    guard.autorizar_test("cierre de pendientes: minoría del adjudicador, matrices de confusión y lista de errores (identificadores) desde el gold congelado y las predicciones ya guardadas; solo etiquetas, sin texto, sin API", PROPOSITO, gold=True)
    gold, docs = ef._leer_gold(gold_final)
    pred, _ = ef._leer_predicciones(predicciones)
    if not pred:
        raise ef.EvaluacionNoAutorizada("no hay predicciones en la carpeta")
    salida, privado = Path(salida), Path(privado)
    salida.mkdir(parents=True, exist_ok=True)
    privado.mkdir(parents=True, exist_ok=True)
    informe_predicciones = informe_predicciones or Path(predicciones) / "PREDICCIONES_INFORME.json"
    res = {"minoria": minoria_del_adjudicador(informe_integracion), "costos": costos_y_tiempos(predicciones, informe_predicciones, len(gold)), "matrices": matrices(gold, pred)}
    (salida / "minoria_del_adjudicador.json").write_text(json.dumps(res["minoria"], ensure_ascii=False, indent=1), encoding="utf-8")
    (salida / "costos_y_tiempos.json").write_text(json.dumps(res["costos"], ensure_ascii=False, indent=1), encoding="utf-8")
    campos = sorted({k for v in res["costos"].values() for k in v})
    _csv(salida / "costos_y_tiempos.csv", [{"brazo": b, **v} for b, v in res["costos"].items() if b != "_total"], ["brazo"] + [c for c in campos])
    (salida / "matrices_de_confusion.json").write_text(json.dumps(res["matrices"], ensure_ascii=False, indent=1), encoding="utf-8")
    filas_m = [{"brazo": b, "eje": eje, "gold": k.split("|")[0], "prediccion": k.split("|")[1], "n": n} for b, m in res["matrices"].items() for eje in ("es_obligacion", "tipo") for k, n in m[eje].items()]
    _csv(salida / "matrices_de_confusion.csv", filas_m, ["brazo", "eje", "gold", "prediccion", "n"])
    pr = precision_recall_por_clase(resultados)
    _csv(salida / "precision_recall_por_clase.csv", pr, ["brazo", "eje", "clase", "soporte", "tp", "fp", "fn", "precision", "recall", "f1"])
    (salida / "eda_gold.json").write_text(json.dumps(eda_gold(gold, docs), ensure_ascii=False, indent=1), encoding="utf-8")
    errs = errores(gold, docs, pred, brazos_errores)
    escritos = []
    for b, filas in errs.items():
        ruta = privado / f"errores_para_lectura_{b}.csv"
        _csv(ruta, filas, ["frag_id", "doc_id", "brazo", "tipo_de_error", "sin_prediccion"])
        escritos.append(ruta.name)
    return {"salida": str(salida), "privado": str(privado), "archivos_privados": escritos, "n_errores": {b: len(f) for b, f in errs.items()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("gold-final", "predicciones", "resultados", "informe-integracion", "salida", "privado"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--brazos-errores", nargs="+", default=["R-gpt", "F-claude"])
    ap.add_argument("--informe-predicciones", type=Path, default=None)
    a = ap.parse_args(argv)
    try:
        r = correr(a.gold_final, a.predicciones, a.resultados, a.informe_integracion, a.salida, a.privado, a.brazos_errores, a.informe_predicciones)
    except ef.EvaluacionNoAutorizada as e:
        print("NO CALCULADO:", e, file=sys.stderr)
        return 2
    print(json.dumps({"salida": r["salida"], "privado": r["privado"], "archivos_privados": r["archivos_privados"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
