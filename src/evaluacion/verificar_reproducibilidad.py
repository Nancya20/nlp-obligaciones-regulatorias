"""Verificación de reproducibilidad de la evaluación final (herramienta, 2026-11-24): recalcula, desde las predicciones guardadas y el gold congelado, las métricas por sistema (F1 y sus
intervalos), las matrices de confusión y los diez contrastes con la corrección de Holm, y los compara con los JSON publicados (`resultados_finales.json` y `matrices_de_confusion.json`).
Las diferencias deberían ser cero. Por el guardián con el propósito `analisis_post_eval` (solo etiquetas y predicciones guardadas; sin texto, sin API, sin predicciones nuevas).
Usa las mismas funciones de la evaluación (`evaluacion_final.evaluar`, `cierre_pendientes.matrices`), la misma selección de mejores sistemas que quedó en el JSON publicado y las mismas réplicas y semilla.
Por pantalla y en el informe solo conteos y rutas de campos (nunca etiquetas, identificadores de fragmento ni texto).

Uso:  python -m src.evaluacion.verificar_reproducibilidad --gold-final G --predicciones CARPETA --resultados resultados_finales.json --matrices matrices_de_confusion.json --salida DIR [--n-boot 2000 --semilla 42]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .. import guard
from . import cierre_pendientes as cp
from . import evaluacion_final as ef

PROPOSITO = "analisis_post_eval"


def _comparar(a, b, ruta: str, difs: list[str], contador: list[int]) -> None:
    """Compara dos estructuras JSON campo a campo, exacto (los números se comparan por igualdad tras el redondeo que ya trae el JSON)."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                difs.append(f"{ruta}/{k}: falta en {'el recalculado' if k not in a else 'el publicado'}")
            else:
                _comparar(a[k], b[k], f"{ruta}/{k}", difs, contador)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            difs.append(f"{ruta}: largo {len(a)} frente a {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _comparar(x, y, f"{ruta}[{i}]", difs, contador)
    else:
        contador[0] += 1
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return
        if a != b:
            difs.append(f"{ruta}: {a!r} frente a {b!r}" if not isinstance(a, str) else f"{ruta}: texto distinto")


def verificar(gold: dict, docs: dict, predicciones: dict, costos: dict, publicado: dict, matrices_publicadas: dict | None, *, n_boot: int = 2000, semilla: int = 42) -> dict:
    nuevo = json.loads(json.dumps(ef.evaluar(gold, docs, predicciones, publicado["seleccion"], costos, n_boot=n_boot, semilla=semilla), ensure_ascii=False, default=ef._limpio))
    out = {}
    for nombre, a, b in (("brazos", nuevo["brazos"], publicado["brazos"]), ("contrastes", nuevo["contrastes"], publicado["contrastes"])):
        difs, n = [], [0]
        _comparar(a, b, nombre, difs, n)
        out[nombre] = {"valores_comparados": n[0], "diferencias": len(difs), "detalle": difs[:50]}
    if matrices_publicadas is not None:
        difs, n = [], [0]
        _comparar(json.loads(json.dumps(cp.matrices(gold, predicciones))), matrices_publicadas, "matrices", difs, n)
        out["matrices"] = {"valores_comparados": n[0], "diferencias": len(difs), "detalle": difs[:50]}
    out["diferencias_totales"] = sum(v["diferencias"] for v in out.values() if isinstance(v, dict))
    out["valores_comparados_totales"] = sum(v["valores_comparados"] for v in out.values() if isinstance(v, dict))
    return out


def correr(gold_final: Path, predicciones: Path, resultados: Path, matrices: Path | None, salida: Path, n_boot: int = 2000, semilla: int = 42) -> dict:
    guard.autorizar_test("verificación de reproducibilidad: recálculo de métricas, matrices y contrastes desde el gold congelado y las predicciones guardadas; solo etiquetas, sin texto, sin API, sin predicciones nuevas", PROPOSITO, gold=True)
    gold, docs = ef._leer_gold(gold_final)
    pred, costos = ef._leer_predicciones(predicciones)
    if not pred:
        raise ef.EvaluacionNoAutorizada("no hay predicciones en la carpeta")
    publicado = json.loads(Path(resultados).read_text(encoding="utf-8"))
    mats = json.loads(Path(matrices).read_text(encoding="utf-8")) if matrices else None
    res = {"n_boot": n_boot, "semilla": semilla, **verificar(gold, docs, pred, costos, publicado, mats, n_boot=n_boot, semilla=semilla),
           "nota": "las diferencias deberían ser cero; solo conteos y rutas de campos"}
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "verificacion_reproducibilidad.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("gold-final", "predicciones", "resultados", "salida"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--matrices", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--semilla", type=int, default=42)
    a = ap.parse_args(argv)
    try:
        r = correr(a.gold_final, a.predicciones, a.resultados, a.matrices, a.salida, a.n_boot, a.semilla)
    except (ef.EvaluacionNoAutorizada, guard.TestAccessError) as e:
        print("NO CALCULADO:", e, file=sys.stderr)
        return 2
    print(json.dumps({k: (v if not isinstance(v, dict) else {"comparados": v["valores_comparados"], "diferencias": v["diferencias"]}) for k, v in r.items() if k not in ("nota",)}, ensure_ascii=False))
    return 0 if r["diferencias_totales"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
