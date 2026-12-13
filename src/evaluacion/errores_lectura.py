"""Archivo de lectura de los errores CON texto (2026-11-22), para el análisis de errores que escribe la investigadora. Se escribe SOLO en una carpeta PRIVADA fuera del repositorio.

Autorizado por la investigadora el 2026-11-22 con un propósito propio del guardián, `analisis_errores_texto`, exclusivo de esta herramienta y cerrado después de generar el archivo (`guard.PROPOSITOS_CERRADOS`):
se abre UNA vez (una línea en el log de acceso real) y se leen las etiquetas del gold congelado, las predicciones ya guardadas y el TEXTO de los fragmentos que son error (de los paquetes de los anotadores, verificado contra
el SHA-256 de `manifest_gold.csv`). Sin API, sin predicciones nuevas. Nada del texto ni de las etiquetas sale por pantalla: solo filas, compartidas, filas por brazo y la ruta del archivo.
Se niega a escribir dentro del repositorio.

`errores_lectura.csv` (UTF-8 con BOM, separador coma), una fila por error y brazo: frag_id, doc_id, norma (tipo de instrumento y número, del inventario de documentos del gold; p. ej. «Resolución ARCOTEL-2025-0092»),
brazo, tipo_error (FP, FN o CT = confusión de tipo), compartido (sí/no: el mismo error en R-gpt y F-claude; «no aplica» en la muestra de E-robertalex), muestra (sí/no), texto, gold (es_obligacion, tipo, destinatario),
predicción del brazo (es_obligacion, tipo, destinatario), justificación del modelo (subtipo y evidencia; vacía en los brazos que no la producen) y tres columnas vacías: causa, gold_discutible, nota. Primero los compartidos.
`muestra`: los compartidos y, si el total de R-gpt y F-claude pasa de 40, 10 por brazo entre los NO compartidos elegidos con `random.Random(42).sample` (semilla 42) sobre los frag_id ordenados; con 40 o menos, todo «sí».
Además se agrega una muestra de 10 errores de E-robertalex (misma semilla), marcados con su brazo, sin justificación.

Uso:  python -m src.evaluacion.errores_lectura --gold-final G --predicciones CARPETA --gold-manifiesto MANIFEST --gold-paquetes PAQUETES --inventario INVENTARIO.parquet --salida CARPETA_PRIVADA
          [--brazos R-gpt F-claude] [--brazo-muestra E-robertalex]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

from .. import guard
from ..eval.metricas_aprobado import normalizar
from . import cierre_pendientes as cp
from . import evaluacion_final as ef

PROPOSITO = "analisis_errores_texto"
SEMILLA = 42
UMBRAL_MUESTRA = 40
POR_BRAZO = 10
N_BRAZO_MUESTRA = 10
CT = {"CONFUSION_TIPO": "CT", "FP": "FP", "FN": "FN"}
CAMPOS = ["frag_id", "doc_id", "norma", "brazo", "tipo_error", "compartido", "muestra", "texto", "gold_es_obligacion", "gold_tipo", "gold_destinatario",
          "pred_es_obligacion", "pred_tipo", "pred_destinatario", "justificacion", "causa", "gold_discutible", "nota"]
SI, NO, NO_APLICA = "sí", "no", "no aplica"
INSTRUMENTOS = {"resolucion": "Resolución", "acuerdo_ministerial": "Acuerdo Ministerial", "acuerdo": "Acuerdo", "ley": "Ley", "reglamento": "Reglamento", "decreto": "Decreto", "decreto_ejecutivo": "Decreto Ejecutivo"}


def nombre_de_norma(jerarquia: str, numero: str) -> str:
    """«Resolución ARCOTEL-2025-0092»: tipo de instrumento (de la jerarquía del inventario) y número limpio (sin el tipo repetido ni espacios alrededor de los guiones)."""
    tipo = INSTRUMENTOS.get(str(jerarquia or "").strip().lower()) or str(jerarquia or "").replace("_", " ").strip().capitalize()
    num = re.sub(r"^\s*(RESOLUCI[OÓ]N|ACUERDO(\s+MINISTERIAL)?|ACUERDO\s+NRO\.?)\s+", "", str(numero or ""), flags=re.IGNORECASE)
    num = re.sub(r"\s*-\s*", "-", num).strip()
    return f"{tipo} {num}".strip()


def normas_del_inventario(doc_ids, inventario: Path) -> dict:
    """{doc_id: «tipo de instrumento y número»} desde el inventario de documentos (solo metadatos: doc_id, jerarquía y número; no se lee ningún texto)."""
    import pandas as pd
    inv = pd.read_parquet(inventario, columns=["doc_id", "jerarquia", "numero"])
    inv = inv[inv.doc_id.isin(list(doc_ids))].drop_duplicates("doc_id")
    return {r.doc_id: nombre_de_norma(r.jerarquia, r.numero) for r in inv.itertuples()}


def leer_textos(frag_ids: list[str], manifiesto: Path, paquetes: Path) -> dict:
    """Texto de los fragmentos pedidos desde los paquetes de los anotadores (los mismos bytes que vieron), verificado con el SHA-256 del manifiesto."""
    with open(manifiesto, encoding="utf-8-sig", newline="") as fh:
        man = {r["frag_id"]: r for r in csv.DictReader(fh)}
    disponibles = {}
    for d in sorted(Path(paquetes).glob("paquete_gold_*/documentos")):
        for arch in d.glob("frag_*.txt"):
            disponibles.setdefault(arch.name, arch)
    textos = {}
    for fid in frag_ids:
        r = man.get(fid)
        if r is None:
            raise ef.EvaluacionNoAutorizada(f"el fragmento {fid} no está en el manifiesto del gold")
        ruta = disponibles.get(r["nombre_opaco"])
        if ruta is None:
            raise ef.EvaluacionNoAutorizada(f"falta el documento {r['nombre_opaco']} en los paquetes del gold")
        b = ruta.read_bytes()
        if ef.sha256_bytes(b) != r["sha256"].strip():
            raise ef.EvaluacionNoAutorizada(f"el documento {r['nombre_opaco']} no coincide con el SHA-256 del manifiesto del gold")
        textos[fid] = b.decode("utf-8")
    return textos


def _etiquetas(decision, *, gold: bool) -> tuple[str, str, str]:
    n = normalizar(decision, gold=gold)
    tipo = ";".join(sorted(n["tipos"])) or ("sin_tipo" if n.get("sin_tipo") else "")
    return n["es"], tipo, ";".join(sorted(n["destinatarios"]))


def _justificacion(p) -> str:
    """Lo que el modelo escribió para justificar (subtipo de «no» y evidencia), si existe."""
    if not isinstance(p, dict):
        return ""
    partes = []
    if p.get("subtipo_no_obligacion"):
        partes.append(f"subtipo: {p['subtipo_no_obligacion']}")
    ev = p.get("evidencia")
    if ev:
        partes.append("evidencia: " + (" | ".join(str(x) for x in ev) if isinstance(ev, (list, tuple)) else str(ev)))
    return " ".join(partes)


def marcar_muestra(filas: list[dict], brazos: list[str]) -> None:
    """Compartidos siempre «sí»; con más de 40 filas, 10 por brazo entre los no compartidos (semilla 42 sobre los frag_id ordenados) y el resto «no»; con 40 o menos, todo «sí»."""
    if len(filas) <= UMBRAL_MUESTRA:
        for f in filas:
            f["muestra"] = SI
        return
    elegidos = set()
    for b in brazos:
        ids = sorted(f["frag_id"] for f in filas if f["brazo"] == b and f["compartido"] == NO)
        elegidos.update((b, i) for i in random.Random(SEMILLA).sample(ids, min(POR_BRAZO, len(ids))))
    for f in filas:
        f["muestra"] = SI if f["compartido"] == SI or (f["brazo"], f["frag_id"]) in elegidos else NO


def _fila(i, t, b, gold, docs, pred, textos, normas, compartido, justificar):
    ge, gt, gd = _etiquetas(gold[i], gold=True)
    pe, pt, pd_ = _etiquetas(pred[b].get(i), gold=False)
    return {"frag_id": i, "doc_id": docs[i], "norma": normas.get(docs[i], ""), "brazo": b, "tipo_error": t, "compartido": compartido, "muestra": "", "texto": textos[i],
            "gold_es_obligacion": ge, "gold_tipo": gt, "gold_destinatario": gd, "pred_es_obligacion": pe, "pred_tipo": pt, "pred_destinatario": pd_,
            "justificacion": _justificacion(pred[b].get(i)) if justificar else "", "causa": "", "gold_discutible": "", "nota": ""}


def ids_de_error(gold: dict, docs: dict, pred: dict, brazos: list[str], brazo_muestra: str | None = None) -> list[str]:
    """frag_id de todos los fragmentos cuyo texto hace falta: errores de los brazos pedidos y la muestra de `brazo_muestra`."""
    errs = cp.errores(gold, docs, pred, list(brazos) + ([brazo_muestra] if brazo_muestra else []))
    ids = {f["frag_id"] for b in brazos for f in errs[b]}
    if brazo_muestra:
        ids |= {f["frag_id"] for f in muestra_del_brazo(errs[brazo_muestra])}
    return sorted(ids)


def muestra_del_brazo(filas_de_error: list[dict], n: int = N_BRAZO_MUESTRA) -> list[dict]:
    """10 errores del brazo con `random.Random(42).sample` sobre los frag_id ordenados (todos si hay menos)."""
    por_id = {f["frag_id"]: f for f in filas_de_error}
    elegidos = random.Random(SEMILLA).sample(sorted(por_id), min(n, len(por_id)))
    return [por_id[i] for i in sorted(elegidos)]


def construir(gold: dict, docs: dict, pred: dict, brazos: list[str], textos: dict, normas: dict, brazo_muestra: str | None = None) -> list[dict]:
    errs = cp.errores(gold, docs, pred, list(brazos) + ([brazo_muestra] if brazo_muestra else []))
    claves = {b: {(f["frag_id"], CT[f["tipo_de_error"]]) for f in errs[b]} for b in brazos}
    comunes = set.intersection(*claves.values()) if len(brazos) > 1 else set()
    filas = []
    for b in brazos:
        for f in errs[b]:
            i, t = f["frag_id"], CT[f["tipo_de_error"]]
            filas.append(_fila(i, t, b, gold, docs, pred, textos, normas, SI if (i, t) in comunes else NO, True))
    filas.sort(key=lambda f: (f["compartido"] != SI, f["frag_id"] if f["compartido"] == SI else f["brazo"], f["brazo"] if f["compartido"] == SI else f["frag_id"]))
    marcar_muestra(filas, brazos)
    if brazo_muestra:                                                      # 10 errores de E-robertalex al final, marcados con su brazo, sin justificación (no la produce)
        for f in muestra_del_brazo(errs[brazo_muestra]):
            fila = _fila(f["frag_id"], CT[f["tipo_de_error"]], brazo_muestra, gold, docs, pred, textos, normas, NO_APLICA, False)
            fila["muestra"] = SI
            filas.append(fila)
    return filas


def _fuera_del_repo(salida: Path) -> None:
    raiz = Path(guard.RAIZ).resolve()
    s = Path(salida).resolve()
    if s == raiz or raiz in s.parents:
        raise ef.EvaluacionNoAutorizada("el archivo con texto de los fragmentos debe escribirse fuera del repositorio")


def correr(gold_final: Path, predicciones: Path, gold_manifiesto: Path, gold_paquetes: Path, inventario: Path, salida: Path, brazos: list[str], brazo_muestra: str | None = "E-robertalex") -> dict:
    _fuera_del_repo(salida)                                              # se niega ANTES de abrir nada protegido
    guard.autorizar_test("lectura de errores con texto (análisis de errores de la investigadora): etiquetas del gold congelado, predicciones guardadas y texto de los fragmentos que son error, "
                         "a un archivo privado fuera del repositorio; sin API, sin imprimir texto", PROPOSITO, gold=True)
    gold, docs = ef._leer_gold(gold_final)
    pred, _ = ef._leer_predicciones(predicciones)
    for b in list(brazos) + ([brazo_muestra] if brazo_muestra else []):
        if b not in pred:
            raise ef.EvaluacionNoAutorizada(f"no hay predicciones del brazo {b}")
    ids = ids_de_error(gold, docs, pred, brazos, brazo_muestra)
    textos = leer_textos(ids, gold_manifiesto, gold_paquetes)
    normas = normas_del_inventario({docs[i] for i in ids}, inventario)
    filas = construir(gold, docs, pred, brazos, textos, normas, brazo_muestra)
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    ruta = salida / "errores_lectura.csv"
    with open(ruta, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CAMPOS, lineterminator="\r\n")
        w.writeheader()
        w.writerows(filas)
    todos = list(brazos) + ([brazo_muestra] if brazo_muestra else [])
    return {"ruta": str(ruta), "filas": len(filas), "compartidas": sum(1 for f in filas if f["compartido"] == SI), "en_muestra": sum(1 for f in filas if f["muestra"] == SI),
            "por_brazo": {b: sum(1 for f in filas if f["brazo"] == b) for b in todos}, "normas_sin_inventario": sum(1 for f in filas if not f["norma"])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("gold-final", "predicciones", "gold-manifiesto", "gold-paquetes", "inventario", "salida"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--brazos", nargs="+", default=["R-gpt", "F-claude"])
    ap.add_argument("--brazo-muestra", default="E-robertalex")
    a = ap.parse_args(argv)
    try:
        r = correr(a.gold_final, a.predicciones, a.gold_manifiesto, a.gold_paquetes, a.inventario, a.salida, a.brazos, a.brazo_muestra)
    except ef.EvaluacionNoAutorizada as e:
        print("NO GENERADO:", e, file=sys.stderr)
        return 2
    print(json.dumps({k: r[k] for k in ("filas", "compartidas", "por_brazo", "ruta")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
