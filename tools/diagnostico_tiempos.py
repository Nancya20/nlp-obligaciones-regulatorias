"""Diagnóstico de tiempos de la corrida de los sistemas con modelos de lenguaje (herramienta de verificación, 2026-11-24).

Explica la diferencia entre la latencia media por llamada (suma de las latencias de las llamadas de cada fragmento, `latencia_s` de las predicciones guardadas) y el tiempo de pared por fragmento
(tiempo del informe de la corrida / fragmentos), SIN suponer causas: de cada sistema toma las marcas de tiempo del registro de gasto (una por llamada, resolución de un segundo), el número de llamadas por
fragmento, la llamada más larga y el hueco más largo entre dos llamadas consecutivas. Lee solo campos numéricos (`latencia_s`, `intentos`, `modelo`, `brazo`, `frag_id`); no abre el gold ni texto.

Uso:  python tools/diagnostico_tiempos.py --predicciones CARPETA --registro-gasto gasto_global.jsonl --salida diagnostico_tiempos.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import median

LLM = ("Z-gpt", "Z-claude", "F-gpt", "F-claude", "R-gpt", "R-claude")


def diagnosticar(predicciones: dict[str, list[dict]], registro: list[dict], tiempos_s: dict[str, float]) -> dict:
    """`predicciones`: {sistema: filas con frag_id, modelo, brazo, latencia_s, intentos}; `registro`: filas del registro de gasto (t, modelo, brazo, frag_id); `tiempos_s`: tiempo de pared por sistema."""
    out = {}
    for b, rs in predicciones.items():
        n = len(rs)
        ids = {r["frag_id"] for r in rs}
        modelo, letra = rs[0]["modelo"], rs[0]["brazo"]
        ts = sorted(datetime.fromisoformat(e["t"]).timestamp() for e in registro if e["modelo"] == modelo and e["brazo"] == letra and e["frag_id"] in ids)
        huecos = [y - x for x, y in zip(ts, ts[1:])]
        lat = [r["latencia_s"] for r in rs]
        pared = float(tiempos_s[b])
        hueco_max = max(huecos) if huecos else 0.0
        llamada_max = max(lat)
        out[b] = {"fragmentos": n, "llamadas_en_registro": len(ts), "llamadas_segun_predicciones": sum(r["intentos"] for r in rs),
                  "tiempo_pared_s": round(pared, 2), "tiempo_pared_s_por_fragmento": round(pared / n, 2),
                  "suma_latencias_s": round(sum(lat), 1), "latencia_media_por_fragmento_s": round(sum(lat) / n, 2), "latencia_mediana_por_fragmento_s": round(float(median(lat)), 2),
                  "intervalo_mediano_entre_llamadas_s": round(float(median(huecos)), 2) if huecos else None,
                  "llamada_mas_larga_s": round(llamada_max, 1), "hueco_mas_largo_entre_llamadas_s": round(hueco_max, 1),
                  "huecos_mayores_de_60_s": sum(1 for h in huecos if h > 60),
                  "tiempo_pared_s_por_fragmento_sin_la_mayor_interrupcion": round((pared - (hueco_max if hueco_max > 60 else 0.0)) / n, 2),
                  # la marca de tiempo se escribe al terminar la llamada: un hueco igual a la llamada más larga es esa llamada; uno mucho mayor es tiempo fuera de las llamadas registradas
                  "la_mayor_interrupcion_es": ("ninguna (huecos de 60 s o menos)" if hueco_max <= 60 else "una llamada única" if hueco_max <= llamada_max + 5 else "tiempo fuera de las llamadas")}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--predicciones", type=Path, required=True)
    ap.add_argument("--registro-gasto", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args(argv)
    pred = {b: [json.loads(l) for l in (a.predicciones / f"{b}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] for b in LLM}
    reg = [json.loads(l) for l in a.registro_gasto.read_text(encoding="utf-8").splitlines() if l.strip()]
    inf = json.loads((a.predicciones / "PREDICCIONES_INFORME.json").read_text(encoding="utf-8"))
    res = diagnosticar(pred, reg, inf["tiempos_s"])
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    a.salida.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({b: {k: v[k] for k in ("tiempo_pared_s_por_fragmento", "latencia_media_por_fragmento_s", "hueco_mas_largo_entre_llamadas_s", "llamada_mas_larga_s")} for b, v in res.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
