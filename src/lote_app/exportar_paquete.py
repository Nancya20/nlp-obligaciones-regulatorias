"""Lote que prepara el PAQUETE DE RESULTADOS de la app (fuera de la app). Solo train y validation; nunca test ni gold.

Entrena B2 (TF-IDF + SVM lineal; `es_obligacion` y `tipo`) con etiquetas DÉBILES (la clase heurística traducida al esquema aprobado) sobre train, predice los fragmentos
candidatos de validation (fuera de muestra) y escribe `manifest.json`, `normas/<doc_id>.json` y `evaluacion.json`. B2 no predice destinatario (no hay etiquetas de entrenamiento
para él): sale vacío. La evidencia de B2 es el fragmento completo (no extrae frases).

Uso:  python -m src.lote_app.exportar_paquete --salida data/app_paquete
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..banco.muestra import referencia_debil, universo
from ..lectura_segura import leer_fragmentos
from ..eval.metricas_aprobado import evaluar_es_obligacion, evaluar_tipo, f1_binario
from ..train.baseline import decision_desde_clase, entrenar_tfidf, predecir_tfidf

RAIZ = Path(__file__).resolve().parents[2]
BASE = RAIZ / "data" / "interim_v2"
MAX_FEATURES, NGRAMAS, SEMILLA = 20_000, (1, 2), 42
ZONA = ["dispositivo", "anexo"]


def _sha_texto(x) -> str:
    return hashlib.sha256((x if isinstance(x, str) else json.dumps(x, sort_keys=True, ensure_ascii=False)).encode("utf-8")).hexdigest()


def _git(*a) -> str:
    try:
        return subprocess.run(["git", "-C", str(RAIZ), *a], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"


def ruta_de(r) -> str:
    partes = []
    if isinstance(r.capitulo, str) and r.capitulo:
        partes.append(r.capitulo)
    if isinstance(r.articulo, str) and r.articulo:
        partes.append("Art. " + r.articulo[:40])
    if r.nivel in ("numeral", "literal", "vineta", "disposicion"):
        partes.append(r.nivel)
    return " > ".join(partes) if partes else "(sin ubicación)"


def entrenar_b2(f: pd.DataFrame, confidenciales: set[str]):
    """Etiquetas débiles de train (candidatos en parte dispositiva o anexo, con clase heurística, sin documentos confidenciales)."""
    tr = f[(f.split == "train") & f.candidato.astype(bool) & f.seccion.isin(ZONA) & f.heur_modal.notna() & ~f.doc_id.isin(confidenciales)]
    dec = [decision_desde_clase(c.upper()) for c in tr.heur_modal]
    es = ["si" if d["es_obligacion"] == "si" else "no" for d in dec]
    textos = tr.texto.tolist()
    cab_es = entrenar_tfidf(textos, es, "svm", SEMILLA, MAX_FEATURES, NGRAMAS)
    ob = [i for i, e in enumerate(es) if e == "si"]
    cab_tipo = entrenar_tfidf([textos[i] for i in ob], [dec[i]["pares"][0]["tipo"] for i in ob], "svm", SEMILLA, MAX_FEATURES, NGRAMAS)
    return cab_es, cab_tipo, len(tr), len(ob)


def predecir_b2(cab_es, cab_tipo, textos: list[str]) -> list[dict]:
    es = predecir_tfidf(cab_es, textos)
    si = [i for i, e in enumerate(es) if e == "si"]
    tipos = dict(zip(si, predecir_tfidf(cab_tipo, [textos[i] for i in si]))) if si else {}
    return [({"es_obligacion": "si", "pares": [{"tipo": tipos[i], "destinatario": None}], "evidencia": t, "motivo": None} if i in tipos
             else {"es_obligacion": "no", "pares": [], "evidencia": "", "motivo": None}) for i, t in enumerate(textos)]


def evaluar(val: pd.DataFrame, pred_por_frag: dict, sin_copia_ids: set[str]) -> list[dict]:
    filas = []
    for nombre, sub in (("Validation, candidatos de la parte dispositiva", val), ("Validation sin copias de train", val[val.frag_id.isin(sin_copia_ids)])):
        gold = [referencia_debil(h) for h in sub.heur_modal]
        pred = [{"es_obligacion": pred_por_frag[i]["es_obligacion"], "pares": pred_por_frag[i]["pares"]} for i in sub.frag_id]
        grupos = sub.doc_id.tolist()
        es = evaluar_es_obligacion(gold, pred, grupos, n_boot=500)
        tipo = evaluar_tipo(gold, pred, grupos, n_boot=500)
        filas.append({"subconjunto": nombre, "n": len(sub), "n_documentos": int(sub.doc_id.nunique()), "f1_es_obligacion": f1_binario(es), "tipo": tipo.to_dict("records")})
    return filas


def construir(salida: Path) -> dict:
    t0 = time.time()
    cols = ["frag_id", "doc_id", "split", "candidato", "seccion", "nivel", "articulo", "capitulo", "pagina", "orden", "texto", "heur_modal", "grupo", "fecha", "jerarquia", "tipo_documento"]
    f = leer_fragmentos(BASE / "fragmentos.parquet", ["train", "val"], cols)      # el test y el gold ni se cargan en memoria
    inv = pd.read_parquet(BASE / "inventario_docs.parquet", columns=["doc_id", "nombre", "sha256"]).drop_duplicates("doc_id").set_index("doc_id")
    conf = set(pd.read_csv(BASE / "documentos_confidenciales.csv").doc_id)
    cab_es, cab_tipo, n_train, n_ob = entrenar_b2(f, conf)
    val_docs = sorted(set(f[f.split == "val"].doc_id) - conf)
    v = f[f.doc_id.isin(val_docs)]
    assert set(v.split) == {"val"}, "un documento de validation trae fragmentos de otro conjunto"
    cand = v[v.candidato.astype(bool) & v.seccion.isin(ZONA)].sort_values(["doc_id", "orden"])
    pred = dict(zip(cand.frag_id, predecir_b2(cab_es, cab_tipo, cand.texto.tolist())))
    u = universo(f)
    metricas = evaluar(cand[cand.heur_modal.notna()], pred, set(u.frag_id))
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "normas").mkdir(exist_ok=True)
    code_hash, datos_sha = _git("rev-parse", "HEAD"), hashlib.sha256((BASE / "fragmentos.parquet").read_bytes()).hexdigest()[:16]
    cfg_b2 = {"modelo": "TF-IDF + LinearSVC (class_weight balanced)", "max_features": MAX_FEATURES, "ngramas": list(NGRAMAS), "semilla": SEMILLA, "etiquetas": "débiles (clase heurística traducida)",
              "entrenamiento_fragmentos": n_train, "entrenamiento_obligaciones": n_ob, "destinatario": "no predicho"}
    huella_b2 = _sha_texto(cfg_b2)[:16]
    normas = []
    for d in val_docs:
        frs = v[v.doc_id == d].sort_values("orden")
        fecha = frs.fecha.dropna().min()
        info = inv.loc[d] if d in inv.index else None
        normas.append({"norma_id": d, "nombre": None if info is None else str(info["nombre"]), "jerarquia": frs.jerarquia.iloc[0], "tipo_documento": frs.tipo_documento.iloc[0],
                       "fecha": None if pd.isna(fecha) else str(fecha)[:10], "split": "val", "confidencial": False, "sha256_pdf": None if info is None else str(info["sha256"]).lower(),
                       "estructura_validada": False})
        analisis = [{"modelo": "b2", "etiqueta": "B2 · TF-IDF + SVM (etiquetas débiles)", "config_huella": huella_b2, "prompt_version": None, "prompt_hash": None, "prompt_texto": None,
                     "parametros": cfg_b2, "code_hash": code_hash, "dataset_version": f"fragmentos.parquet sha256:{datos_sha}", "creado": datetime.now().isoformat(timespec="seconds"),
                     "duracion_s": None, "entrada_hash": _sha_texto(frs[frs.frag_id.isin(pred)].texto.tolist()), "salida_hash": _sha_texto({k: pred[k] for k in frs.frag_id if k in pred}),
                     "nota": "precalculado por el lote; B2 no predice destinatario; evidencia = fragmento completo",
                     "predicciones": {k: pred[k] for k in frs.frag_id if k in pred}}]
        fr_json = [{"frag_id": r.frag_id, "orden": int(r.orden), "texto": r.texto, "seccion": r.seccion, "nivel": r.nivel, "articulo": r.articulo if isinstance(r.articulo, str) else None,
                    "capitulo": r.capitulo if isinstance(r.capitulo, str) else None, "pagina": None if pd.isna(r.pagina) else int(r.pagina), "candidato": bool(r.candidato), "ruta": ruta_de(r),
                    "referencia_debil": {"clase_heuristica": r.heur_modal} if isinstance(r.heur_modal, str) else None} for r in frs.itertuples()]
        (salida / "normas" / f"{d}.json").write_text(json.dumps({"fragmentos": fr_json, "analisis": analisis}, ensure_ascii=False), encoding="utf-8")
    m0, m1 = metricas
    ev = {"titulo": "B2 (TF-IDF + SVM con etiquetas débiles) en validation", "referencia": "Referencia DÉBIL: la clase heurística traducida al esquema aprobado; no hay etiquetas humanas en validation. Mide acuerdo con la heurística, no verdad.",
          "limites": f"Validation tiene {len(val_docs)} documentos: los intervalos son poco fiables. B2 no predice destinatario. CIRCULARIDAD: B2 se entrena con etiquetas heurísticas y se califica contra la misma heurística, por eso las cifras son altas; miden cuánto aprendió la heurística, no la exactitud real. Resultado preliminar; no sustituye la evaluación final en test.",
          "indicadores": [{"nombre": "F1 es_obligacion (sin copias)", "valor": f"{m1['f1_es_obligacion']['f1']:.3f}", "nota": f"n = {m1['n']} fragmentos"},
                          {"nombre": "F1 es_obligacion (todos)", "valor": f"{m0['f1_es_obligacion']['f1']:.3f}", "nota": f"n = {m0['n']} fragmentos"},
                          {"nombre": "Documentos de validation", "valor": str(len(val_docs)), "nota": "con parte dispositiva"},
                          {"nombre": "Entrenamiento (train)", "valor": f"{n_train:,}".replace(",", " "), "nota": f"{n_ob} con obligación débil"}],
          "tabla": {"columnas": ["Subconjunto", "n", "Documentos", "F1 es_obligacion", "Tipo (resumen)"],
                    "filas": [[m["subconjunto"], m["n"], m["n_documentos"], f"{m['f1_es_obligacion']['f1']:.3f} [IC95 por documento {m['f1_es_obligacion']['f1_lo']:.2f}–{m['f1_es_obligacion']['f1_hi']:.2f}]", "; ".join(f"{t.get('clase', '?')}: {t.get('f1', float('nan')):.2f}" for t in m["tipo"])] for m in metricas]}}
    (salida / "evaluacion.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    man = {"formato_version": 1, "creado": datetime.now().isoformat(timespec="seconds"), "code_hash": code_hash, "fuente": f"fragmentos.parquet sha256:{datos_sha}", "normas": normas,
           "modelos": [{"id": "b2", "config_huella": huella_b2, "parametros": cfg_b2}], "segundos": round(time.time() - t0, 1)}
    (salida / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"normas": len(normas), "candidatos_predichos": len(pred), "metricas": metricas}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--salida", default=str(RAIZ / "data" / "app_paquete"))
    a = ap.parse_args(argv)
    r = construir(Path(a.salida))
    print(json.dumps({k: v for k, v in r.items() if k != "metricas"}, ensure_ascii=False))
    for m in r["metricas"]:
        print(m["subconjunto"], "| n", m["n"], "| docs", m["n_documentos"], "| F1 es_obligacion", round(m["f1_es_obligacion"]["f1"], 3), "| tipo", [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()} for t in m["tipo"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
