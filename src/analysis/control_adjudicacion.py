"""Control de FORMATO de la entrega de calibración + adjudicación de un adjudicador del gold (CSV).

El CSV de adjudicación es parte del gold: su lectura pasa por `src.guard` con el propósito `gold_control_formato` (queda en `reports/test_access.log`, como cualquier lectura del gold).
Corrección del 2026-11-18: el 18-nov el control de la adjudicación de A4 se hizo con un script que NO pasó por el guardián e imprimió un conteo agregado de sí/no (no se usó para nada;
la selección ya estaba fijada). Desde esta herramienta, el control NO imprime ni guarda distribuciones de etiquetas (conteos de sí/no, tipos o destinatarios), ni agregadas ni por documento.

Solo reporta: filas, documentos esperados, encontrados, faltantes y ajenos, documentos válidos, valores no permitidos y reglas R0–R9 por clase. De la calibración, solo columnas y filas.
Extrae a una carpeta de trabajo (nunca toca el ZIP original) y no integra nada.

Uso:  python -m src.analysis.control_adjudicacion --entrega entrega-calibracion-adjudicacion-<usuario>.zip --paquete-documentos <paquete_adjudicacion_<usuario>/documentos>
          --salida <carpeta FUERA del repo> [--registro-accesos reports/test_access.log]
Salida: 0 si no hay nada que corregir; 1 si hay algo que corregir; 2 error de uso o formato.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

from .. import guard
from .adjudicacion_gold import CAMPOS, AdjudicacionInvalida, procesar_adjudicacion
from .consistencia_piloto import REGLAS

PROPOSITO = "gold_control_formato"
CAMPOS_CALIBRACION = ["ejemplo", "es_obligacion", "subtipo_no_obligacion", "tipo", "destinatario", "observaciones"]
MIEMBROS_ESPERADOS = {"adjudicacion.csv"}
TOPE_MIEMBRO = 1_000_000
# Únicas claves que puede tener el informe: ninguna es una distribución de etiquetas.
CLAVES_DEL_INFORME = {"archivos_esperados", "archivos_encontrados", "filas", "documentos_esperados", "documentos_encontrados", "documentos_faltantes", "documentos_ajenos",
                      "documentos_validos", "valores_no_permitidos", "reglas_por_clase", "documentos_con_problemas", "calibracion", "formato_ok", "pedir_correccion", "normalizacion", "problemas_por_documento"}


def _regla(msg: str) -> str | None:
    m = re.search(r"\((R\d)\)", msg)
    if m:
        return m.group(1)
    if "es_obligacion con valores distintos" in msg:
        return "R2"
    if "es_obligacion vacío" in msg:
        return "R1"
    if "subtipo con es_obligacion" in msg:
        return "R4"
    return None


def _problemas_por_documento(errores: list[str], faltantes: set[str], rechazados: frozenset = frozenset()) -> dict[str, list[str]]:
    """Por documento (identificador opaco): en qué columna hay un valor no permitido, qué regla incumple o si falta su fila. SOLO metadatos: nunca el valor de una celda."""
    out: dict[str, set[str]] = {}
    for d in faltantes:
        out.setdefault(d, set()).add("fila rechazada: número de columnas distinto de 6 o columnas 1 a 5 no válidas" if d in rechazados else "falta: no tiene fila en el CSV")
    for e in errores:
        m = re.match(r"(frag_[0-9a-f]+\.txt): (.*)", e)
        if not m:
            continue
        doc, msg = m.groups()
        col = re.match(r"valor no permitido en (\w+)", msg)
        if col:
            out.setdefault(doc, set()).add(f"columna {col.group(1)}: valor no permitido")
            continue
        if msg.startswith("falta en el CSV"):
            continue
        r = _regla(msg)
        out.setdefault(doc, set()).add(f"regla {r}" if r else "otra regla de consistencia")
    return {d: sorted(v) for d, v in sorted(out.items())}


def controlar_csv(csv_ruta: Path, esperados: set[str], proposito: str = PROPOSITO, derivados: Path | None = None) -> dict:
    """Informe de formato de un CSV de adjudicación. Pasa por el guardián (vía `procesar_adjudicacion`). Sin distribuciones de etiquetas.
    Normaliza antes el formato (codificación, separador, espacios/mayúsculas/tildes de los valores); con `derivados`, deja la copia UTF-8 y su SHA-256; el original no se toca."""
    res, errores, estructura, filas = procesar_adjudicacion(csv_ruta, esperados, proposito, derivados)
    encontrados = {r["nombre_documento"] for r in filas}
    faltantes, ajenos = esperados - encontrados, encontrados - esperados
    por_regla: Counter = Counter()
    con_problemas: set[str] = set()
    no_permitidos = 0
    for e in errores:
        doc = e.split(":")[0] if e.startswith("frag_") else None
        if doc:
            con_problemas.add(doc)
        if "valor no permitido" in e:
            no_permitidos += 1
        r = _regla(e)
        if r:
            por_regla[r] += 1
    reglas = {f"{r} (clase {REGLAS[r]['clase']})": n for r, n in sorted(por_regla.items())}
    informe = {"filas": estructura["filas"], "documentos_esperados": len(esperados), "documentos_encontrados": len(encontrados & esperados), "documentos_faltantes": len(faltantes),
               "documentos_ajenos": len(ajenos), "documentos_validos": len(res), "valores_no_permitidos": no_permitidos, "reglas_por_clase": reglas,
               "documentos_con_problemas": sorted(con_problemas | faltantes)}
    informe["problemas_por_documento"] = _problemas_por_documento(errores, faltantes, frozenset(estructura["documentos_con_fila_rechazada"]))
    informe["normalizacion"] = estructura                  # codificación, separador, filas, valores normalizados y SHA-256: ningún valor de celda
    informe["formato_ok"] = not errores
    informe["pedir_correccion"] = bool(errores)
    return informe


def controlar_calibracion(csv_ruta: Path) -> dict:
    """Solo estructura de la calibración (columnas y filas): no se leen ni se reportan sus valores."""
    with open(csv_ruta, encoding="utf-8-sig", newline="") as fh:
        r = csv.reader(fh)
        cab = next(r, [])
        n = sum(1 for _ in r)
    return {"columnas_ok": cab == CAMPOS_CALIBRACION, "filas": n}


def _extraer(zip_ruta: Path, destino: Path) -> dict[str, Path]:
    """Extrae a `destino` solo los miembros esperados (lista cerrada), con tope de tamaño; el ZIP original no se modifica."""
    salida: dict[str, Path] = {}
    destino.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_ruta) as z:
        nombres = z.namelist()
        for n in nombres:
            if Path(n).name != n or n in ("", ".", ".."):
                raise AdjudicacionInvalida("el ZIP trae rutas o carpetas que no se esperan: se revisa a mano")
        cal = [n for n in nombres if re.fullmatch(r"calibracion-[A-Za-z0-9._-]+\.csv", n)]
        permitidos = MIEMBROS_ESPERADOS | set(cal)
        if z.testzip() is not None or not MIEMBROS_ESPERADOS <= set(nombres):
            raise AdjudicacionInvalida("el ZIP está dañado o no trae adjudicacion.csv")
        for n in sorted(permitidos & set(nombres)):
            if z.getinfo(n).file_size > TOPE_MIEMBRO:
                raise AdjudicacionInvalida(f"{n} supera el tope de tamaño")
            ruta = destino / n
            datos = z.read(n)
            if ruta.exists() and ruta.read_bytes() != datos:
                raise AdjudicacionInvalida(f"{ruta.name} ya existe en la carpeta de trabajo con otro contenido: no se sobrescribe")
            ruta.write_bytes(datos)
            salida[n] = ruta
    return salida


def controlar_entrega(zip_ruta: Path, paquete_documentos: Path, salida: Path) -> dict:
    guard.autorizar_test("gold: control de formato de la entrega de calibración + adjudicación en CSV (solo conteos y reglas; sin distribuciones de etiquetas)", PROPOSITO)
    extraidos = _extraer(zip_ruta, Path(salida) / "derivados" / Path(zip_ruta).stem)
    esperados = {p.name for p in Path(paquete_documentos).glob("*.txt")}
    informe: dict = {"archivos_esperados": sorted(MIEMBROS_ESPERADOS) + ["calibracion-<usuario>.csv"], "archivos_encontrados": sorted(extraidos)}
    informe.update(controlar_csv(extraidos["adjudicacion.csv"], esperados, derivados=Path(salida) / "derivados" / (Path(zip_ruta).stem + "_normalizado")))
    cal = [p for n, p in extraidos.items() if n.startswith("calibracion-")]
    informe["calibracion"] = controlar_calibracion(cal[0]) if cal else {"columnas_ok": False, "filas": 0}
    if not cal or not informe["calibracion"]["columnas_ok"]:
        informe["formato_ok"], informe["pedir_correccion"] = False, True
    assert set(informe) <= CLAVES_DEL_INFORME, set(informe) - CLAVES_DEL_INFORME           # el informe nunca crece con distribuciones por descuido
    return informe


def controlar_archivo(csv_ruta: Path, paquete_documentos: Path, salida: Path) -> dict:
    """Control de un `adjudicacion.csv` suelto (no ZIP): mismo informe, con la copia derivada en `salida/derivados`."""
    esperados = {p.name for p in Path(paquete_documentos).glob("*.txt")}
    informe = controlar_csv(csv_ruta, esperados, derivados=Path(salida) / "derivados")
    assert set(informe) <= CLAVES_DEL_INFORME, set(informe) - CLAVES_DEL_INFORME
    return informe


def generar_base_correccion(csv_ruta: Path, paquete_documentos: Path, destino: Path) -> dict:
    """Archivo base para que el anotador corrija SU PROPIA entrega: `destino/adjudicacion.csv` en UTF-8, comas, encabezado exacto, columnas separadas y valores tal como quedan tras la normalización
    de formato (sin ningún otro cambio). Los documentos esperados que no tienen fila se agregan al final con las demás celdas vacías. Pasa por el guardián; devuelve solo conteos y el SHA-256."""
    esperados = {p.name for p in Path(paquete_documentos).glob("*.txt")}
    _, _, _, filas = procesar_adjudicacion(csv_ruta, esperados, PROPOSITO)
    presentes = {f["nombre_documento"] for f in filas}
    nuevas = [{c: (d if c == "nombre_documento" else "") for c in CAMPOS} for d in sorted(esperados - presentes)]
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    ruta = destino / "adjudicacion.csv"
    with open(ruta, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CAMPOS, lineterminator=chr(10))
        w.writeheader()
        w.writerows(filas + nuevas)
    return {"filas_copiadas": len(filas), "filas_agregadas": len(nuevas), "sha256": hashlib.sha256(ruta.read_bytes()).hexdigest()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--entrega", type=Path, help="ZIP de la entrega (adjudicacion.csv + calibracion-<usuario>.csv)")
    ap.add_argument("--csv", type=Path, help="en lugar de --entrega: un CSV de adjudicación suelto")
    ap.add_argument("--paquete-documentos", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True, help="carpeta FUERA del repositorio")
    ap.add_argument("--registro-accesos", type=Path)
    ap.add_argument("--base-correccion", type=Path, help="con --csv: carpeta donde dejar adjudicacion.csv normalizado (más filas vacías de los documentos faltantes) para que el anotador lo corrija")
    a = ap.parse_args(argv)
    if a.registro_accesos:
        guard.RUTA_LOG = a.registro_accesos
    if bool(a.entrega) == bool(a.csv):
        ap.error("se da --entrega o --csv (uno solo)")
    if a.base_correccion:
        if not a.csv:
            ap.error("--base-correccion va con --csv")
        try:
            print(json.dumps(generar_base_correccion(a.csv, a.paquete_documentos, a.base_correccion), indent=1))     # solo conteos y huella
        except AdjudicacionInvalida as e:
            print("ENTREGA NO PROCESADA:", e, file=sys.stderr)
            return 2
        return 0
    origen = a.entrega or a.csv
    try:
        if a.entrega:
            informe = controlar_entrega(a.entrega, a.paquete_documentos, a.salida)
        else:
            guard.autorizar_test("gold: control de formato de un CSV de adjudicación suelto (solo conteos y reglas)", PROPOSITO)
            informe = controlar_archivo(a.csv, a.paquete_documentos, a.salida)
    except AdjudicacionInvalida as e:
        print("ENTREGA NO PROCESADA:", e, file=sys.stderr)
        return 2
    a.salida.mkdir(parents=True, exist_ok=True)
    (a.salida / f"control_{origen.stem}.json").write_text(json.dumps(informe, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in informe.items() if k != "documentos_con_problemas"} | {"documentos_con_problemas": len(informe["documentos_con_problemas"])}, ensure_ascii=False, indent=1))
    return 1 if informe["pedir_correccion"] else 0


if __name__ == "__main__":
    sys.exit(main())
