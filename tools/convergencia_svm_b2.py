"""Convergencia del SVM de B2: reentrenar con `max_iter` suficiente y comparar SOLO en validation (bloque B de las observaciones del tutor, 2026-11-24).

Método y criterio registrados ANTES de calcular en `docs/decisiones/plan_analisis_estadistico.md` (historial, 2026-11-24 11:05) y en su bitácora. Solo train y validation (splits no protegidos, por
`src.lectura_segura`), etiquetas heurísticas; no evalúa nada en la prueba ni abre el gold; la configuración de B2 de la puerta 3 no se modifica.

B2 = `B2_CONFIG` (C = 50,78; 30 000 rasgos; n-gramas 1 a 2; sublinear_tf; class_weight balanceado; semilla 42), dos cabezas como `predicciones_final.entrenar_b2`: `es_obligacion` y `tipo`.
Se varía SOLO `max_iter` en la escalera fija 1 000 (original), 10 000, 100 000, 1 000 000; «suficiente» = el menor valor sin ConvergenceWarning en ninguna cabeza. Se reporta, por valor: aviso de
convergencia por cabeza, iteraciones alcanzadas (`n_iter_`) y, en validation completo y sin copias de train (principal), el F1 de la clase «si» de `es_obligacion` y el F1 macro del `tipo`
(cabeza de tipo aplicada a los fragmentos de validation con es_obligacion = «si» heurístico). Criterio: |Δ| < 0,005 en ambos F1 principales → «no cambia de forma apreciable»; si no, «cambia» (con signo).

Uso:  python tools/convergencia_svm_b2.py --salida convergencia_svm_b2.json
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

ESCALERA = (1_000, 10_000, 100_000, 1_000_000)
UMBRAL_CAMBIO = 0.005


def pipeline_svm(textos, etiquetas, max_iter: int, config: dict):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC
    pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=config["max_features"], ngram_range=tuple(config["ngramas"]), sublinear_tf=config["sublinear_tf"])),
                     ("clf", LinearSVC(C=config["C"], random_state=config["semilla"], class_weight=config["class_weight"], max_iter=max_iter))])
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        pipe.fit(list(textos), list(etiquetas))
    converge = not any(issubclass(a.category, ConvergenceWarning) for a in avisos)
    return pipe, converge, int(np.max(pipe.named_steps["clf"].n_iter_))


def entrenar_cabezas(tr_textos, tr_es, tr_tipo_obl_textos, tr_tipo, max_iter: int, config: dict) -> dict:
    cab_es, ok_es, it_es = pipeline_svm(tr_textos, tr_es, max_iter, config)
    cab_tipo, ok_tipo, it_tipo = pipeline_svm(tr_tipo_obl_textos, tr_tipo, max_iter, config)
    return {"cab_es": cab_es, "cab_tipo": cab_tipo, "converge_es": ok_es, "converge_tipo": ok_tipo, "iteraciones_es": it_es, "iteraciones_tipo": it_tipo}


def f1s(cabezas: dict, val_textos, val_es, val_tipo_por_indice: dict, mascara) -> dict:
    """F1 de la clase «si» y F1 macro del tipo sobre el subconjunto `mascara` de validation (True = incluido)."""
    from sklearn.metrics import f1_score
    m = np.asarray(mascara, dtype=bool)
    if not m.any():
        return {"f1_si": float("nan"), "f1_macro_tipo": float("nan"), "n": 0}
    textos = np.asarray(val_textos, dtype=object)
    es_real = np.asarray(val_es, dtype=object)
    es_pred = cabezas["cab_es"].predict(list(textos[m]))
    f1_si = f1_score(es_real[m], es_pred, pos_label="si", average="binary", zero_division=0)
    idx = [i for i in np.flatnonzero(m) if i in val_tipo_por_indice]
    if idx:
        tipo_pred = cabezas["cab_tipo"].predict([textos[i] for i in idx])
        f1_tipo = f1_score([val_tipo_por_indice[i] for i in idx], tipo_pred, average="macro", zero_division=0)
    else:
        f1_tipo = float("nan")
    return {"f1_si": float(f1_si), "f1_macro_tipo": float(f1_tipo), "n": int(m.sum()), "n_tipo": len(idx)}


def lectura(original: dict, suficiente: dict | None) -> dict:
    """Δ = suficiente − original en los F1 de la cifra principal (validation sin copias) y la frase fijada de antemano."""
    if suficiente is None:
        return {"max_iter_suficiente": None, "frase": "ningún valor de la escalera converge: se reporta así"}
    d_si = suficiente["f1_si"] - original["f1_si"]
    d_tipo = suficiente["f1_macro_tipo"] - original["f1_macro_tipo"]
    cambia = abs(d_si) >= UMBRAL_CAMBIO or abs(d_tipo) >= UMBRAL_CAMBIO
    return {"delta_f1_si": round(float(d_si), 4), "delta_f1_macro_tipo": round(float(d_tipo), 4), "cambia": bool(cambia),
            "frase": ("«cambia» (con su signo)" if cambia else "«la no convergencia no cambia de forma apreciable el F1 de validation»")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args(argv)
    import pandas as pd
    from src.eval.copias import huella, marcar_copias
    from src.evaluacion import predicciones_final as pf
    from src.lectura_segura import leer_fragmentos
    from src.train.baseline import decision_desde_clase
    cols = ["frag_id", "doc_id", "candidato", "seccion", "texto", "heur_modal", "grupo"]
    f = leer_fragmentos(pf.PARQUET, ["train", "val"], cols)
    conf = set(pd.read_csv(pf.CONFIDENCIALES, encoding="utf-8-sig").doc_id)
    ok = f.candidato.astype(bool) & f.seccion.isin(pf.ZONA) & f.heur_modal.notna() & ~f.doc_id.isin(conf)
    tr, va = f[ok & (f.split == "train")], f[ok & (f.split == "val")]
    dec_tr = [decision_desde_clase(c.upper()) for c in tr.heur_modal]
    es_tr = ["si" if d["es_obligacion"] == "si" else "no" for d in dec_tr]
    ob = [i for i, e in enumerate(es_tr) if e == "si"]
    tr_textos = tr.texto.tolist()
    tipo_tr = [dec_tr[i]["pares"][0]["tipo"] for i in ob]
    dec_va = [decision_desde_clase(c.upper()) for c in va.heur_modal]
    es_va = ["si" if d["es_obligacion"] == "si" else "no" for d in dec_va]
    tipo_va = {i: d["pares"][0]["tipo"] for i, d in enumerate(dec_va) if d["es_obligacion"] == "si"}
    copia = marcar_copias([huella(t) for t in va.texto], va.grupo.to_numpy(), [huella(t) for t in tr.texto], tr.grupo.to_numpy())
    va_textos = va.texto.tolist()
    res = {"config": pf.B2_CONFIG, "n_train": len(tr), "n_train_obligaciones": len(ob), "n_validation": len(va), "n_validation_con_copia": int(copia.sum()), "escalera": [], "umbral_cambio": UMBRAL_CAMBIO}
    suficiente = None
    for mi in ESCALERA:
        cab = entrenar_cabezas(tr_textos, es_tr, [tr_textos[i] for i in ob], tipo_tr, mi, pf.B2_CONFIG)
        fila = {"max_iter": mi, "converge_es_obligacion": cab["converge_es"], "converge_tipo": cab["converge_tipo"], "iteraciones_es_obligacion": cab["iteraciones_es"], "iteraciones_tipo": cab["iteraciones_tipo"],
                "validation_sin_copias": f1s(cab, va_textos, es_va, tipo_va, ~copia), "validation_completo": f1s(cab, va_textos, es_va, tipo_va, np.ones(len(va), dtype=bool))}
        res["escalera"].append(fila)
        print(json.dumps({k: fila[k] for k in ("max_iter", "converge_es_obligacion", "converge_tipo", "iteraciones_es_obligacion", "iteraciones_tipo")}), flush=True)
        if cab["converge_es"] and cab["converge_tipo"]:
            suficiente = fila
            break
    original = res["escalera"][0]
    res["max_iter_suficiente"] = suficiente["max_iter"] if suficiente else None
    res["lectura_validation_sin_copias"] = lectura(original["validation_sin_copias"], suficiente["validation_sin_copias"] if suficiente else None)
    res["lectura_validation_completo"] = lectura(original["validation_completo"], suficiente["validation_completo"] if suficiente else None)
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    a.salida.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"max_iter_suficiente": res["max_iter_suficiente"], "sin_copias": res["lectura_validation_sin_copias"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
