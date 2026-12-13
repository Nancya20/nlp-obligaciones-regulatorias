"""Adjudicación experta de la investigadora (análisis de sensibilidad 2; enmienda del 2026-11-20, registrada ANTES de abrir la prueba): su etiqueta reemplaza a la mayoría de tres solo en los fragmentos NO unánimes en
`es_obligacion`, solo en una versión DESCRIPTIVA del gold (`gold_experto.json`), fuera de la familia de Holm. El gold principal (`gold_final.json`) no cambia y es el único que decide H1 a H3.
Limitación declarada: la investigadora no es una anotadora independiente.

`armar`: por el guardián (propósito `gold_experto`), genera el paquete a ciegas: los textos de los fragmentos no unánimes (copia de los bytes, verificada contra el SHA-256 del manifiesto del gold) con un NOMBRE OPACO NUEVO
(`exp_<hex>.txt`, que no es el de ningún paquete de anotadores), en orden aleatorio con semilla fija, y una plantilla CSV en blanco con el mismo encabezado de la adjudicación. Sin votos, etiquetas ni indicios de los anotadores
(ni siquiera el motivo por el que el fragmento está en el paquete). La clave nombre nuevo → frag_id va en OTRA carpeta, aparte del paquete.
`construir`: cuando ella entrega el CSV, valida su formato con la misma herramienta de la adjudicación (todo documento presente y válido; ningún error de consistencia: su etiqueta debe ser completa) y escribe
`gold_experto.json` (el gold final con su etiqueta en esos fragmentos) con su huella, SIN tocar `gold_final.json` (se verifica su SHA-256 antes y después). Por pantalla, solo conteos y huellas.

Uso:  python -m src.analysis.adjudicacion_experta armar --gold-final G --unanimes U --manifiesto M --paquetes P --guia GUIA --salida PAQUETE --clave CARPETA_CLAVE [--semilla 20261120]
      python -m src.analysis.adjudicacion_experta construir --csv adjudicacion.csv --paquete-documentos PAQUETE/documentos --clave CARPETA_CLAVE --gold-final G --salida SALIDA
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path

from .. import guard
from .adjudicacion_gold import CAMPOS, AdjudicacionInvalida, procesar_adjudicacion

PROPOSITO = "gold_experto"
SEMILLA = 20261120


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _ids(ruta: Path, clave: str | None) -> list[str]:
    datos = json.loads(Path(ruta).read_text(encoding="utf-8"))
    if clave is None:
        return [f["frag_id"] for f in datos]
    return list(datos[clave])


def armar(gold_final: Path, unanimes: Path, manifiesto: Path, paquetes: Path, salida: Path, clave: Path, guia: Path | None = None, semilla: int = SEMILLA) -> dict:
    guard.autorizar_test("gold: paquete de adjudicación experta de la investigadora (copia de bytes de los fragmentos no unánimes con nombre opaco nuevo; solo conteos y huellas)", PROPOSITO)
    todos = set(_ids(gold_final, None))
    un = set(_ids(unanimes, "frag_ids"))
    if not un <= todos or not un:
        raise AdjudicacionInvalida("el subconjunto unánime debe ser no vacío y estar contenido en el gold final")
    no_un = sorted(todos - un)
    if not no_un:
        raise AdjudicacionInvalida("no hay fragmentos no unánimes: no hay nada que adjudicar")
    with open(manifiesto, encoding="utf-8-sig", newline="") as fh:
        man = {r["frag_id"]: r for r in csv.DictReader(fh)}
    rng = random.Random(semilla)
    orden = list(no_un)
    rng.shuffle(orden)                                              # aleatorio con semilla fija
    usados: set[str] = set()
    nombres: dict[str, str] = {}
    for fid in orden:
        while True:
            n = f"exp_{rng.getrandbits(40):010x}.txt"
            if n not in usados:
                usados.add(n)
                nombres[fid] = n
                break
    salida, clave = Path(salida), Path(clave)
    if (salida / "documentos").exists() and any((salida / "documentos").iterdir()):
        raise AdjudicacionInvalida("el paquete ya existe: no se sobrescribe")
    (salida / "documentos").mkdir(parents=True, exist_ok=True)
    (salida / "guia").mkdir(parents=True, exist_ok=True)
    clave.mkdir(parents=True, exist_ok=True)
    for fid in orden:
        fila = man[fid]
        fuentes = sorted(Path(paquetes).glob(f"paquete_gold_*/documentos/{fila['nombre_opaco']}"))
        if not fuentes:
            raise AdjudicacionInvalida("falta un documento en los paquetes del gold")
        datos = fuentes[0].read_bytes()                              # solo bytes: nunca se decodifica ni se imprime
        if _sha(datos) != fila["sha256"].strip():
            raise AdjudicacionInvalida("un documento no coincide con el SHA-256 del manifiesto")
        (salida / "documentos" / nombres[fid]).write_bytes(datos)
    plantilla = salida / "plantilla_adjudicacion_experta.csv"
    with open(plantilla, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(CAMPOS)
        for fid in orden:
            w.writerow([nombres[fid], "", "", "", "", ""])
    if guia:
        shutil.copy2(guia, salida / "guia" / Path(guia).name)
    (salida / "INSTRUCCIONES.md").write_text(
        "# Adjudicación experta (a ciegas)\n\nEtiqueta, **desde cero** y con la guía v2.3, los documentos de `documentos/`, como si los anotaras por primera vez. No tienes ni debes buscar ninguna otra etiqueta ni ninguna predicción de ningún modelo.\n\n"
        "Rellena `plantilla_adjudicacion_experta.csv` (guárdalo como `adjudicacion.csv`, UTF-8, separado por comas, encabezado exacto) con las mismas reglas de la adjudicación:\n"
        "- Una fila por **par** (tipo, destinatario); un documento con dos conductas lleva dos filas con el mismo nombre y el mismo `es_obligacion`.\n"
        "- `es_obligacion`: `si` o `no` (siempre). `subtipo_no_obligacion`: solo con `no`; vacío o `constitutiva`.\n"
        "- `tipo`: `mandato`, `prohibicion` o `habilitacion`; todo `si` lleva al menos una fila con tipo y un `no` no lleva ninguna.\n"
        "- `destinatario`: `operador`, `regulador` (solo la ARCOTEL) o `usuario_final`, o vacío. Una fila con destinatario pero sin tipo no es válida.\n"
        "- Celdas vacías: vacías de verdad. No cambies los nombres de los documentos ni agregues o quites documentos.\n", encoding="utf-8")
    huellas = {"plantilla_sha256": _sha(plantilla.read_bytes())}
    ruta_clave = clave / "clave_privada.json"
    ruta_clave.write_text(json.dumps({"semilla": semilla, "n": len(orden), "nombre_a_frag_id": {nombres[f]: f for f in orden}}, ensure_ascii=False, indent=1), encoding="utf-8")
    huellas["clave_sha256"] = _sha(ruta_clave.read_bytes())
    return {"fragmentos_del_paquete": len(orden), "fragmentos_del_gold": len(todos), "semilla": semilla, **huellas, "paquete": str(salida), "clave": str(clave)}


def construir(csv_ruta: Path, paquete_documentos: Path, clave: Path, gold_final: Path, salida: Path) -> dict:
    """Valida la entrega de la investigadora y escribe `gold_experto.json` con su huella; `gold_final.json` no se toca."""
    huella_antes = _sha(Path(gold_final).read_bytes())
    k = json.loads((Path(clave) / "clave_privada.json").read_text(encoding="utf-8"))
    nombre_a_frag = k["nombre_a_frag_id"]
    esperados = {p.name for p in Path(paquete_documentos).glob("*.txt")}
    if esperados != set(nombre_a_frag):
        raise AdjudicacionInvalida("los documentos del paquete no coinciden con la clave")
    res, errores, estructura, _ = procesar_adjudicacion(Path(csv_ruta), esperados, PROPOSITO)
    if errores or len(res) != len(esperados):
        raise AdjudicacionInvalida(f"la adjudicación experta no está completa y válida: {len(errores)} error(es) de formato y {len(esperados) - len(res)} documento(s) sin etiqueta válida; se corrige antes de construir el gold experto")
    por_frag = {nombre_a_frag[n]: v for n, v in res.items()}
    gold = json.loads(Path(gold_final).read_text(encoding="utf-8"))
    nuevo = []
    for f in gold:
        f = dict(f)
        if f["frag_id"] in por_frag:
            v = por_frag[f["frag_id"]]
            f["decision"] = {"es_obligacion": v["es"], "pares": [{"tipo": t, "destinatario": d} for t, d in v["pares"]]}
            f["origen"] = "adjudicación experta de la investigadora (descriptivo; reemplaza a la mayoría solo en esta versión)"
            f["estado"] = "experto"
        nuevo.append(f)
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    ruta = salida / "gold_experto.json"
    ruta.write_text(json.dumps(nuevo, ensure_ascii=False, indent=1), encoding="utf-8")
    huella = _sha(ruta.read_bytes())
    (salida / "HUELLA_gold_experto.txt").write_text(f"{huella}  gold_experto.json  (descriptivo; {len(por_frag)} fragmentos con etiqueta experta)\n", encoding="utf-8")
    if _sha(Path(gold_final).read_bytes()) != huella_antes:
        raise AdjudicacionInvalida("gold_final.json cambió durante la construcción: no debe ocurrir")
    return {"fragmentos_del_gold": len(gold), "con_etiqueta_experta": len(por_frag), "gold_experto_sha256": huella, "gold_final_sha256_sin_cambio": huella_antes,
            "normalizacion": {k_: v for k_, v in estructura.items() if k_ in ("codificacion", "separador", "filas", "valores_normalizados")}}


def coincidencia(gold_final: Path, gold_experto: Path, clave: Path) -> dict:
    """Validación experta descriptiva: coincidencia entre `gold_experto` y `gold_final` en los fragmentos que adjudicó la investigadora (los no unánimes), SOLO con conteos y porcentajes: de `es_obligacion` en todos
    y, entre los que ambos marcan «sí», del conjunto de tipos. Sin etiquetas ni distribuciones. Pasa por el guardián (`gold_experto`); no modifica ningún archivo."""
    guard.autorizar_test("gold: validación experta descriptiva (coincidencia entre el gold experto y el gold final en los fragmentos adjudicados; solo conteos y porcentajes)", PROPOSITO)
    ids = set(json.loads((Path(clave) / "clave_privada.json").read_text(encoding="utf-8"))["nombre_a_frag_id"].values())
    fin = {f["frag_id"]: f["decision"] for f in json.loads(Path(gold_final).read_text(encoding="utf-8"))}
    exp = {f["frag_id"]: f["decision"] for f in json.loads(Path(gold_experto).read_text(encoding="utf-8"))}
    if not ids or not ids <= set(fin) or set(fin) != set(exp):
        raise AdjudicacionInvalida("el gold experto, el gold final y la clave no son consistentes")
    es_ok = sum(1 for i in ids if fin[i]["es_obligacion"] == exp[i]["es_obligacion"])
    ambos_si = [i for i in ids if fin[i]["es_obligacion"] == "si" and exp[i]["es_obligacion"] == "si"]
    tipos = lambda d: frozenset(p["tipo"] for p in d["pares"])
    tipo_ok = sum(1 for i in ambos_si if tipos(fin[i]) == tipos(exp[i]))
    pct = lambda a, b: round(100 * a / b, 1) if b else None
    return {"fragmentos_adjudicados": len(ids), "es_obligacion": {"coinciden": es_ok, "de": len(ids), "porcentaje": pct(es_ok, len(ids))},
            "tipo_entre_los_que_ambos_marcan_si": {"coinciden": tipo_ok, "de": len(ambos_si), "porcentaje": pct(tipo_ok, len(ambos_si))}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("armar")
    for k in ("gold-final", "unanimes", "manifiesto", "paquetes", "salida", "clave"):
        a.add_argument(f"--{k}", type=Path, required=True)
    a.add_argument("--guia", type=Path)
    a.add_argument("--semilla", type=int, default=SEMILLA)
    v = sub.add_parser("coincidencia")
    for k in ("gold-final", "gold-experto", "clave"):
        v.add_argument(f"--{k}", type=Path, required=True)
    c = sub.add_parser("construir")
    for k in ("csv", "paquete-documentos", "clave", "gold-final", "salida"):
        c.add_argument(f"--{k}", type=Path, required=True)
    x = ap.parse_args(argv)
    try:
        if x.cmd == "armar":
            r = armar(x.gold_final, x.unanimes, x.manifiesto, x.paquetes, x.salida, x.clave, x.guia, x.semilla)
        elif x.cmd == "coincidencia":
            r = coincidencia(x.gold_final, x.gold_experto, x.clave)
        else:
            r = construir(x.csv, x.paquete_documentos, x.clave, x.gold_final, x.salida)
    except AdjudicacionInvalida as e:
        print("NO PROCESADO:", e, file=sys.stderr)
        return 2
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
