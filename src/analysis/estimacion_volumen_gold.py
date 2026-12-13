"""Estimación del volumen de gold: cuántas obligaciones salen de los 400 fragmentos planificados y cuántos positivos por
clase hacen falta para un F1 con IC 95 % de ±0,05. No toca `config.yaml` ni lee datos protegidos.

Hechos de entrada (con su fuente):
  - Composición heurística de la muestra telecom de 200 (`reports/muestreo_test_v3_t2_rng_estable.md`, §3): la heurística
    `heur_modal` es solo de estratificación, NO es etiqueta.
  - Fragmentos candidatos con marcador modal en TRAIN+VALIDATION telecom (`data/dataset/dataset_v1`): 26,3 % de los candidatos.
Supuestos (NO medidos; no hay ninguna etiqueta humana todavía): precisión del marcador modal y tasa de obligaciones que la
heurística no marca. El piloto (primeras etiquetas humanas) los reemplazará con datos.

Uso: python -m src.analysis.estimacion_volumen_gold
"""
from __future__ import annotations

import numpy as np

HEUR_TELECOM_200 = {"obligacion": 44, "prohibicion": 26, "permiso": 54, "potestad": 23, "constitutiva": 14, "ninguna": 39}
TIPO_DE_HEUR = {"obligacion": "mandato", "prohibicion": "prohibición", "permiso": "habilitación", "potestad": "habilitación"}
# (precisión del marcador modal, fracción de obligaciones entre los fragmentos sin marcador)
ESCENARIOS = {"bajo": (0.60, 0.15), "central": (0.75, 0.08), "alto": (0.90, 0.03)}
FRAC_CANDIDATOS_CON_MARCADOR = 0.263
RENDIMIENTO_OOD_COMPETENCIA = (0.40, 0.60)          # fracción de obligaciones supuesta en los otros 200 fragmentos
HEUR_PROHIBICION_EN_POOL_TEST = 30                  # fragmentos con marcador de prohibición en todo el pool post-T2


def obligaciones_telecom(precision: float, perdidas: float, heur: dict | None = None) -> dict:
    """Obligaciones esperadas en la muestra telecom de 200 y su reparto por tipo (V4: mandato, prohibición, habilitación)."""
    h = heur or HEUR_TELECOM_200
    con_marcador = {k: v for k, v in h.items() if k in TIPO_DE_HEUR}
    por_tipo: dict[str, float] = {}
    for k, n in con_marcador.items():
        por_tipo[TIPO_DE_HEUR[k]] = por_tipo.get(TIPO_DE_HEUR[k], 0.0) + precision * n
    perdidas_n = perdidas * h["ninguna"]
    total_marcado = sum(por_tipo.values())
    for t in por_tipo:                                   # las perdidas se reparten en proporción
        por_tipo[t] += perdidas_n * por_tipo[t] / total_marcado
    return {"total": sum(por_tipo.values()), "por_tipo": por_tipo}


def semiancho_f1(n_pos: int, f: float, nsim: int = 20000, seed: int = 42, razon_negativos: float = 3.0) -> float:
    """Semiancho del IC 95 % percentil de F1 cuando precisión = recall = f, con `n_pos` positivos independientes."""
    rng = np.random.default_rng(seed)
    n, neg = int(n_pos), int(n_pos * razon_negativos)
    fpr = n * (1 - f) / neg                              # P = f  =>  FP esperados = n·(1−f)
    tp = rng.binomial(n, f, nsim)
    fp = rng.binomial(neg, fpr, nsim)
    f1 = 2 * tp / (2 * tp + fp + (n - tp))
    lo, hi = np.percentile(f1, [2.5, 97.5])
    return float((hi - lo) / 2)


def positivos_necesarios(f: float, semiancho: float = 0.05, paso: int = 5, tope: int = 3000, deff: float = 1.0) -> int:
    """Positivos por clase para que el semiancho sea ≤ `semiancho`; `deff` es el efecto de diseño por agrupamiento
    en documentos (1 = fragmentos independientes)."""
    for n in range(10, tope, paso):
        if semiancho_f1(n, f, nsim=8000) <= semiancho:
            return int(np.ceil(n * deff))
    return tope


def main() -> None:
    print("## Obligaciones esperadas en la muestra telecom de 200 (supuestos; no hay etiquetas humanas)\n")
    print("| escenario | precisión marcador | obligaciones entre «ninguna» | obligaciones | mandato | prohibición | habilitación |")
    print("|---|---|---|---|---|---|---|")
    for nombre, (p, m) in ESCENARIOS.items():
        r = obligaciones_telecom(p, m)
        t = r["por_tipo"]
        print(f"| {nombre} | {p:.0%} | {m:.0%} | {r['total']:.0f} | {t['mandato']:.0f} | {t['prohibición']:.0f} | {t['habilitación']:.0f} |")
    print("\n## Positivos por clase para un semiancho de IC 95 % ≤ 0,05 (precisión = recall = F1)\n")
    print("| F1 esperado | fragmentos independientes | DEFF 1,7 | DEFF 3,0 |")
    print("|---|---|---|---|")
    for f in (0.6, 0.7, 0.8, 0.9):
        n = positivos_necesarios(f)
        print(f"| {f:.1f} | {n} | {int(np.ceil(n * 1.7))} | {int(np.ceil(n * 3.0))} |")
    print("\n## Semiancho esperado con los positivos disponibles (F1 = 0,8; fragmentos independientes)\n")
    for n in (20, 30, 40, 60, 110, 135):
        print(f"- {n} positivos: ±{semiancho_f1(n, 0.8):.3f}")


if __name__ == "__main__":
    main()
