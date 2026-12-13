"""Conversion MECANICA de la plantilla devuelta por el revisor independiente (xlsx) al formato CSV de la plantilla original.

Solo cambia el contenedor y la disposicion: toma las columnas por el NOMBRE de la cabecera (nombre_documento, es_obligacion, subtipo_no_obligacion, tipo, destinatario, observaciones),
omite la columna de numeracion, la columna de texto del fragmento y la fila de explicaciones de la guia, y escribe UTF-8 con coma. Los valores de las celdas se copian TAL CUAL (sin recortar
espacios, sin cambiar mayusculas ni tildes: eso lo hace despues, y con DIFF, `revision_independiente.normalizar_formato`). No lee ni toca ninguna etiqueta de oro. No decide nada.

Uso: python tools/xlsx_a_csv_revision_independiente.py ARCHIVO.xlsx SALIDA.csv   (no modifica el xlsx de entrada)
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import openpyxl

CABECERA = ["nombre_documento", "es_obligacion", "subtipo_no_obligacion", "tipo", "destinatario", "observaciones"]


def convertir(xlsx: Path, salida: Path) -> dict:
    wb = openpyxl.load_workbook(xlsx, data_only=True)
    ws = wb.worksheets[0]
    filas = list(ws.iter_rows(values_only=True))
    cab = [("" if c is None else str(c).strip()) for c in filas[0]]
    idx = []
    for n in CABECERA:
        if n not in cab:
            raise SystemExit(f"falta la columna {n!r} en la cabecera del xlsx: {cab}")
        idx.append(cab.index(n))
    omitidas, salida_filas = [], []
    for i, f in enumerate(filas[1:], start=2):
        nombre = f[idx[0]]
        if nombre is None or str(nombre).strip() == "":
            omitidas.append(i)              # fila de explicaciones de la guia o fila vacia
            continue
        salida_filas.append([("" if f[j] is None else str(f[j])) for j in idx])
    with open(salida, "w", encoding="utf-8", newline="") as h:
        w = csv.writer(h, lineterminator="\n")
        w.writerow(CABECERA)
        w.writerows(salida_filas)
    return {"hojas": wb.sheetnames, "cabecera_xlsx": cab, "filas_de_datos": len(salida_filas), "filas_omitidas_sin_nombre": omitidas}


if __name__ == "__main__":
    print(convertir(Path(sys.argv[1]), Path(sys.argv[2])))
