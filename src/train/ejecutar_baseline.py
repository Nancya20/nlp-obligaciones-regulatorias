"""Ejecuta Tarea A sobre TRAIN/VALIDATION humanos; nunca abre el test."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from .baseline import (clasificar_reglas, clasificar_reglas_aprobado, entrenar_tfidf, entrenar_tfidf_aprobado, predecir_tfidf,
                       predecir_tfidf_aprobado)
from ..annotation.registro_anotaciones import CLASES_TAREA_A, validar_con_texto, validar_decision_aprobada
from ..dedup.casi_duplicados import normalizar
from ..eval.metricas import conteos_tarea_a, evaluar_con_ic, matriz_confusion
from ..eval.metricas_aprobado import evaluar_ejes
from ..experiments.registro import nuevo_experimento
from ..guard import exigir_revision_visual


def decision_de(r: dict) -> dict:
    """Decisión del esquema aprobado de un registro del dataset (`pares` puede venir como lista o como texto JSON)."""
    pares = r.get("pares")
    if isinstance(pares, str):
        pares = json.loads(pares)
    return {"es_obligacion": r.get("es_obligacion"), "subtipo_no_obligacion": r.get("subtipo_no_obligacion"), "pares": pares or []}


def _esquema_aprobado(datos: dict[str, list[dict]]) -> bool:
    """True si TODOS los registros traen es_obligacion; False si ninguno; mezclar los dos esquemas es un error (no se comparan)."""
    marcas = {r.get("es_obligacion") is not None for split in datos.values() for r in split}
    if len(marcas) > 1:
        raise ValueError("el dataset mezcla registros del esquema aprobado y del antiguo de 6 clases")
    return marcas == {True}


def cargar_desarrollo(ruta: Path, split: str) -> list[dict]:
    if split not in {"train", "val"}:
        raise ValueError("solo TRAIN/VALIDATION")
    registros = [json.loads(l) for l in Path(ruta).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not registros:
        raise ValueError("split vacío")
    ids = set()
    for r in registros:
        if r.get("split") != split or not isinstance(r.get("doc_id"), str) or not r["doc_id"].strip():
            raise ValueError("split o documento inválido")
        if r.get("frag_id") in ids:
            raise ValueError("fragmento duplicado")
        ids.add(r.get("frag_id"))
        if r.get("estado_anotacion") != "VALIDADO" or r.get("fuente_etiqueta") not in {"HUMANA", "ADJUDICADA"}:
            raise ValueError("faltan etiquetas humanas validadas; no se sustituyen por heurísticas")
        if r.get("es_obligacion") is not None:                      # esquema APROBADO: es_obligacion + pares (sin clase_deontica)
            validar_decision_aprobada(decision_de(r))
        else:                                                         # esquema antiguo de 6 clases
            validar_con_texto({**r, "tipo_deontico": r.get("clase_deontica"),
                              "estado": r.get("estado_anotacion"), "version": r.get("version_anotacion")}, r.get("texto"))
        if r.get("dominio") not in {"telecom", "competencia", "general"}:
            raise ValueError("dominio requerido")
        if "texto_origen" in r:
            exigir_revision_visual(pd.DataFrame([r]))
    return registros


def verificar_separacion(train: list[dict], val: list[dict]) -> None:
    for campo in ("doc_id", "frag_id"):
        if {r[campo] for r in train} & {r[campo] for r in val}:
            raise ValueError(f"fuga TRAIN/VALIDATION: {campo}")
    if {normalizar(r["texto"]) for r in train} & {normalizar(r["texto"]) for r in val}:
        raise ValueError("texto duplicado entre TRAIN/VALIDATION")


def _ejecutar_aprobado(datos: dict[str, list[dict]], modelo: str, semilla: int, n_boot: int, raiz: Path | None, version: str, hashes: dict) -> dict:
    """Baseline en el esquema aprobado (es_obligacion + pares) sobre TRAIN → VALIDATION, por dominio. Nunca abre el test.
    Escribe una tabla por eje (`metricas_es_obligacion.csv`, `metricas_tipo.csv`, `metricas_destinatario.csv`, `similitud_destinatario.csv`),
    la tasa de fragmentos sin predicción por dominio (`sin_prediccion.json`, aparte del F1) y las predicciones."""
    inicio = time.perf_counter()
    textos_val = [r["texto"] for r in datos["val"]]
    if modelo == "reglas":
        mods, pred = None, [clasificar_reglas_aprobado(t) for t in textos_val]
    else:
        mods = entrenar_tfidf_aprobado([r["texto"] for r in datos["train"]], [decision_de(r) for r in datos["train"]], modelo, semilla)
        pred = predecir_tfidf_aprobado(mods, textos_val)
    tablas: dict[str, list[pd.DataFrame]] = {"es_obligacion": [], "tipo": [], "destinatario": [], "similitud": []}
    sin_pred: dict[str, dict] = {}
    for dominio in sorted({r["dominio"] for r in datos["val"]}):
        idx = [i for i, r in enumerate(datos["val"]) if r["dominio"] == dominio]
        res = evaluar_ejes([decision_de(datos["val"][i]) for i in idx], [pred[i] for i in idx], [datos["val"][i]["doc_id"] for i in idx],
                           n_boot=n_boot, semilla=semilla)
        sin_pred[dominio] = res["sin_prediccion"]
        tablas["es_obligacion"].append(res["es_obligacion"].assign(dominio=dominio))
        if res["tipo"] is not None:
            tablas["tipo"].append(res["tipo"].assign(dominio=dominio))
            tablas["destinatario"].append(res["destinatario"]["f1"].assign(dominio=dominio))
            tablas["similitud"].append(res["destinatario"]["similitud"].assign(dominio=dominio))
    exp = nuevo_experimento(f"baseline/{modelo}", "no_aplica", version, raiz=raiz,
        metadata={"tarea": "A (esquema aprobado: es_obligacion + pares)", "split": "val", "semilla": semilla, "n_boot": n_boot,
                  "duracion_segundos": time.perf_counter() - inicio, "hashes_datos": hashes,
                  "tasa_sin_prediccion": {d: v["tasa_sin_prediccion"] for d, v in sin_pred.items()},
                  "validacion": "desarrollo; no es evaluación final ni cierre de tesis"})
    carpeta = (Path(raiz) if raiz else Path(__file__).resolve().parents[2]) / "experiments" / exp["experiment_id"]
    for nombre, lista in (("es_obligacion", "metricas_es_obligacion"), ("tipo", "metricas_tipo"), ("destinatario", "metricas_destinatario"),
                          ("similitud", "similitud_destinatario")):
        if tablas[nombre]:
            pd.concat(tablas[nombre], ignore_index=True).to_csv(carpeta / f"{lista}.csv", index=False)
    (carpeta / "sin_prediccion.json").write_text(json.dumps(sin_pred, ensure_ascii=False, indent=2), encoding="utf-8")
    with (carpeta / "predicciones.jsonl").open("w", encoding="utf-8") as f:
        for r, d in zip(datos["val"], pred):
            f.write(json.dumps({"frag_id": r["frag_id"], "es_obligacion": d["es_obligacion"], "pares": d.get("pares", [])}, ensure_ascii=False) + "\n")
    if mods is not None:
        joblib.dump(mods, carpeta / "modelo.joblib")
    return exp


def ejecutar(dataset: Path, modelo: str, semilla: int = 42, n_boot: int = 2000,
             raiz: Path | None = None) -> dict:
    if modelo not in {"reglas", "logreg", "svm"}:
        raise ValueError("baseline desconocido")
    if type(n_boot) is not int or n_boot < 1:
        raise ValueError("n_boot debe ser positivo")
    dataset = Path(dataset)
    manifest = json.loads((dataset / "MANIFEST.json").read_text(encoding="utf-8"))
    version = manifest.get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("MANIFEST requiere version")
    rutas = {"train": dataset / "train.jsonl", "val": dataset / "validation.jsonl"}
    hashes = {s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in rutas.items()}
    for split, nombre in (("train", "train"), ("val", "validation")):
        if manifest.get("hashes_export", {}).get(nombre) != hashes[split]:
            raise ValueError(f"hash ausente o alterado: {nombre}")
    datos = {s: cargar_desarrollo(p, s) for s, p in rutas.items()}
    verificar_separacion(datos["train"], datos["val"])
    if _esquema_aprobado(datos):
        return _ejecutar_aprobado(datos, modelo, semilla, n_boot, raiz, version, hashes)
    inicio = time.perf_counter()
    pipe = None if modelo == "reglas" else entrenar_tfidf(
        [r["texto"] for r in datos["train"]], [r["clase_deontica"] for r in datos["train"]], modelo, semilla)
    textos = [r["texto"] for r in datos["val"]]
    pred = [clasificar_reglas(t) for t in textos] if pipe is None else predecir_tfidf(pipe, textos)
    tablas, matrices = [], {}
    for dominio in sorted({r["dominio"] for r in datos["val"]}):
        indices = [i for i, r in enumerate(datos["val"]) if r["dominio"] == dominio]
        gold = [datos["val"][i]["clase_deontica"] for i in indices]
        estimado = [pred[i] for i in indices]
        grupos = [datos["val"][i]["doc_id"] for i in indices]
        tabla = evaluar_con_ic(conteos_tarea_a(gold, estimado, CLASES_TAREA_A), CLASES_TAREA_A,
                               grupos=grupos, n_boot=n_boot, semilla=semilla)
        tabla["dominio"] = dominio
        tablas.append(tabla)
        matrices[dominio] = matriz_confusion(gold, estimado, CLASES_TAREA_A)
    exp = nuevo_experimento(f"baseline/{modelo}", "no_aplica", version, raiz=raiz,
        metadata={"tarea": "A", "split": "val", "semilla": semilla, "n_boot": n_boot,
                  "duracion_segundos": time.perf_counter() - inicio,
                  "hashes_datos": hashes,
                  "validacion": "desarrollo; no es evaluación final ni cierre de tesis"})
    carpeta = (Path(raiz) if raiz else Path(__file__).resolve().parents[2]) / "experiments" / exp["experiment_id"]
    pd.concat(tablas, ignore_index=True).to_csv(carpeta / "metricas.csv", index=False)
    for dominio, matriz in matrices.items():
        matriz.to_csv(carpeta / f"confusion_{dominio}.csv")
    with (carpeta / "predicciones.jsonl").open("w", encoding="utf-8") as f:
        for r, etiqueta in zip(datos["val"], pred):
            f.write(json.dumps({"frag_id": r["frag_id"], "tipo_deontico": etiqueta}) + "\n")
    if pipe is not None:
        joblib.dump(pipe, carpeta / "modelo.joblib")
    return exp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--modelo", choices=["reglas", "logreg", "svm"], required=True)
    parser.add_argument("--semilla", type=int, default=42)
    args = parser.parse_args()
    print(ejecutar(args.dataset, args.modelo, args.semilla)["experiment_id"])


if __name__ == "__main__":
    main()
