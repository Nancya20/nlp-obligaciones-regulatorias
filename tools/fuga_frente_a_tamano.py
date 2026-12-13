"""Fuga frente a tamaño: purga real de duplicados frente a un recorte aleatorio del mismo tamaño en la validación cruzada con etiquetas heurísticas (bloque B de las observaciones del tutor, 2026-11-24).

Método y criterio registrados ANTES de calcular en `docs/decisiones/plan_analisis_estadistico.md` (historial, 2026-11-24 11:05) y en su bitácora. Solo train (etiquetas heurísticas `heur_modal`, 6 clases),
sin prueba ni gold. k = 5, semilla de los pliegues 42, SVM con la configuración fija de B2 (C = 50,78; 30 000 rasgos; n-gramas 1 a 2; sin reajustar por condición); F1 macro medio de los pliegues.

Condiciones: (F) por fragmento (StratifiedKFold), sin modificar; (D) por documento (GroupKFold), sin purga; (P) por documento con la purga real de copias exactas y casi duplicados (`cv_utils.purgar`);
(R) por documento con un recorte ALEATORIO del entrenamiento de cada pliegue del mismo tamaño que la purga real de ese pliegue, con las semillas registradas 42 a 51.
Lectura: Δ_total = F1(D) − F1(P); Δ_tamaño = F1(D) − media F1(R); Δ_duplicados = media F1(R) − F1(P). Si F1(P) < mínimo de las réplicas R: «la caída con la purga excede la del recorte al azar»; si no:
«no se distingue del efecto del tamaño».

Uso:  python tools/fuga_frente_a_tamano.py --salida fuga_frente_a_tamano.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
CURSO = RAIZ / "proyecto_final_curso_analitica_datos"
SEMILLAS = tuple(range(42, 52))
K, SEMILLA_PLIEGUES = 5, 42
PARAMS = {"C": 50.78, "max_features": 30_000, "ngram_max": 2}


def recorte_aleatorio(partes, descartados_por_pliegue, semilla: int):
    """Quita del entrenamiento de cada pliegue, al azar y sin reposición, tantos fragmentos como descartó la purga real de ese pliegue."""
    rng = np.random.default_rng(semilla)
    out = []
    for (tr, te), n in zip(partes, descartados_por_pliegue):
        quitar = rng.choice(len(tr), size=int(n), replace=False)
        mantener = np.ones(len(tr), dtype=bool)
        mantener[quitar] = False
        out.append((tr[mantener], te))
    return out


def lectura(f1_d: float, f1_p: float, f1_r: list[float]) -> dict:
    m = float(np.mean(f1_r))
    excede = f1_p < min(f1_r)
    return {"f1_documento_sin_purga": round(f1_d, 4), "f1_purga_real": round(f1_p, 4), "f1_recorte_aleatorio_media": round(m, 4), "f1_recorte_aleatorio_min": round(min(f1_r), 4),
            "f1_recorte_aleatorio_max": round(max(f1_r), 4), "delta_total": round(f1_d - f1_p, 4), "delta_tamano": round(f1_d - m, 4), "delta_duplicados": round(m - f1_p, 4),
            "frase": ("«la caída con la purga excede la que produce reducir el entrenamiento al azar»" if excede else "«no se distingue del efecto del tamaño»")}


def f1_cv(modelo_fn, textos, etiquetas, partes) -> list[float]:
    from sklearn.metrics import f1_score
    t, e = np.asarray(textos, dtype=object), np.asarray(etiquetas, dtype=object)
    out = []
    for tr, te in partes:
        pipe = modelo_fn(t[tr].tolist(), e[tr].tolist())
        out.append(float(f1_score(e[te].tolist(), pipe.predict(t[te].tolist()), average="macro", zero_division=0)))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args(argv)
    os.environ["NLP_DATASET_VERSION"] = "dataset_v2"
    sys.path.insert(0, str(RAIZ))
    sys.path.insert(0, str(CURSO))
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    from cv_utils import grupos_de_duplicados, purgar                       # noqa: E402
    from modelo_tfidf_tunable import entrenar_tfidf_tunable                  # noqa: E402
    from preparar_datos import preparar                                      # noqa: E402
    d = preparar()
    textos = np.array(d["textos_train"], dtype=object)
    etiquetas = np.array(d["etiquetas_train"], dtype=object)
    docs = np.asarray(d["docs_train"], dtype=object)
    dup = grupos_de_duplicados(d["frags_train"])

    def modelo(t, e):
        return entrenar_tfidf_tunable(t, e, modelo="svm", semilla=42, max_features=PARAMS["max_features"], ngram_range=(1, PARAMS["ngram_max"]), C=PARAMS["C"])

    partes_f = list(StratifiedKFold(n_splits=K, shuffle=True, random_state=SEMILLA_PLIEGUES).split(textos, etiquetas))
    partes_d = list(GroupKFold(n_splits=K, shuffle=True, random_state=SEMILLA_PLIEGUES).split(textos, etiquetas, groups=docs))
    partes_p, purga = purgar(textos, partes_d, dup)
    res = {"k": K, "semilla_pliegues": SEMILLA_PLIEGUES, "params_fijos": PARAMS, "semillas_recorte": list(SEMILLAS), "n_train": len(textos), "purga": purga}
    f1 = {}
    for nombre, partes in (("fragmento", partes_f), ("documento", partes_d), ("purga_real", partes_p)):
        f1[nombre] = f1_cv(modelo, textos, etiquetas, partes)
        print(nombre, round(float(np.mean(f1[nombre])), 4), flush=True)
    f1["recorte"] = []
    for s in SEMILLAS:
        f1["recorte"].append(float(np.mean(f1_cv(modelo, textos, etiquetas, recorte_aleatorio(partes_d, purga["descartados_por_pliegue"], s)))))
        print("recorte", s, round(f1["recorte"][-1], 4), flush=True)
    res["f1_macro_por_pliegue"] = {k: v for k, v in f1.items() if k != "recorte"}
    res["f1_macro_medio"] = {"fragmento": float(np.mean(f1["fragmento"])), "documento": float(np.mean(f1["documento"])), "purga_real": float(np.mean(f1["purga_real"])), "recorte_por_semilla": dict(zip(map(str, SEMILLAS), f1["recorte"]))}
    res["lectura"] = lectura(float(np.mean(f1["documento"])), float(np.mean(f1["purga_real"])), f1["recorte"])
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    a.salida.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res["lectura"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
