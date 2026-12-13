"""Resumen CONOCIDO SIN ANALISIS de la recepcion de la revision independiente (solo conteos; no usa el gold, la adjudicacion ni la clave).

Compara el primer archivo (version analizada) con el segundo (que NO se analiza) documento por documento SOLO en las etiquetas del revisor
(es_obligacion, subtipo, tipo, destinatario) y cuenta: filas, documentos con varios pares, documentos cuya decision cambia y de ellos los de es_obligacion.
Registra tambien nombre, SHA-256, tamano de ambos archivos (la hora de recepcion consta en la bitacora: las copias de trabajo no conservan la hora original). No imprime ni guarda texto de fragmentos ni observaciones.

Uso: python tools/resumen_recepcion_revision_independiente.py PRIMERO.xlsx SEGUNDO.xlsx SALIDA.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import openpyxl

CAMPOS = ("es_obligacion", "subtipo_no_obligacion", "tipo", "destinatario")


def _carga(p: Path) -> tuple[dict, int]:
    ws = openpyxl.load_workbook(p, data_only=True).worksheets[0]
    filas = [["" if c is None else str(c) for c in r] for r in ws.iter_rows(values_only=True)]
    cab = filas[0]
    ix = {n: cab.index(n) for n in ("nombre_documento",) + CAMPOS}
    d: dict[str, list] = defaultdict(list)
    for f in filas[1:]:
        if f[ix["nombre_documento"]].strip():            # omite la fila de explicaciones de la guia
            d[f[ix["nombre_documento"]]].append(tuple(f[ix[k]] for k in CAMPOS))
    return d, sum(len(v) for v in d.values())


def _ficha(p: Path) -> dict:
    return {"nombre": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}


def resumir(primero: Path, segundo: Path) -> dict:
    a, na = _carga(primero)
    b, nb = _carga(segundo)
    assert set(a) == set(b), "los dos archivos deben tener los mismos documentos"
    cambian = [n for n in a if sorted(a[n]) != sorted(b[n])]
    es_cambian = [n for n in cambian if {x[0] for x in a[n]} != {x[0] for x in b[n]}]
    return {"primer_archivo": _ficha(primero), "segundo_archivo": _ficha(segundo), "documentos": len(a),
            "filas_primero": na, "filas_segundo": nb,
            "documentos_con_varios_pares_primero": sum(1 for v in a.values() if len(v) > 1), "documentos_con_varios_pares_segundo": sum(1 for v in b.values() if len(v) > 1),
            "documentos_con_decision_distinta": len(cambian), "documentos_con_es_obligacion_distinta": len(es_cambian), "documentos_con_decision_igual": len(a) - len(cambian),
            "nota": "solo conteos de etiquetas del revisor entre sus dos archivos; el segundo no se analiza contra el gold ni contra la adjudicacion; no incluye texto ni observaciones"}


if __name__ == "__main__":
    r = resumir(Path(sys.argv[1]), Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in r.items() if k not in ("primer_archivo", "segundo_archivo", "nota")})
