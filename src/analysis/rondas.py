"""Comparación y sustitución DETERMINISTA entre la ronda 1 y la ronda 2 del piloto (decisiones de la investigadora, 2026-11-12, fijadas antes de calcular cualquier acuerdo).

Regla: el protocolo de la ronda 2 era corregir solo los documentos de la lista de cada anotador. Para los documentos que un anotador cambie FUERA de su lista (por la huella del CONTENIDO normalizado de las capas del
esquema: `es_obligacion`, subtipo y pares tipo-destinatario con sus offsets, ordenados; ignora ids y orden de serialización) se usa su versión de la ronda 1. La sustitución es por documento, con huellas, y **no modifica
los ZIP originales**: escribe un ZIP derivado (miembros ordenados, fechas fijas: misma entrada, mismos bytes) y un CSV de procedencia con la huella del archivo de anotación usado en cada documento.
Decisión 5 (casos ambiguos que queden en la ronda 2): `excluir_documentos` quita del ZIP derivado las anotaciones de esos documentos de ese anotador; el cálculo los deja fuera y se reporta el número.

No imprime etiquetas ni texto; solo huellas, identificadores de documento y conteos. Los accesos reales pasan por `src.guard` (propósito `piloto_acuerdo`) en quien llama.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

from .recepcion_piloto import leer_proyecto

CAPAS = ("ExtraccionObligacion", "ClasificacionObligacion")
FECHA_FIJA = (1980, 1, 1, 0, 0, 0)


class RondasInvalidas(ValueError):
    pass


def huella_semantica(xmi: bytes) -> str:
    """SHA-256 del contenido normalizado de las capas del esquema, ordenado; no imprime valores."""
    if b"<!DOCTYPE" in xmi or b"<!ENTITY" in xmi:
        raise RondasInvalidas("XMI con DTD")
    try:
        from defusedxml import ElementTree as ET
    except ImportError:
        import xml.etree.ElementTree as ET
    items = []
    for el in ET.fromstring(xmi):
        local = el.tag.rsplit("}", 1)[-1]
        ns = el.tag.rsplit("}", 1)[0] if "}" in el.tag else ""
        if "webanno/custom" not in ns or local not in CAPAS:
            continue
        a = el.attrib
        items.append((local, a.get("es_obligacion", ""), a.get("subtipo_no_obligacion", ""), a.get("tipo", ""), a.get("destinatario", ""), a.get("begin", ""), a.get("end", "")))
    return hashlib.sha256(json.dumps(sorted(items), ensure_ascii=False).encode("utf-8")).hexdigest()


def anotaciones(zip_ruta: Path, usuario: str) -> dict[str, dict]:
    """{documento: {zip_sha, xmi_sha, sem, estado}} del archivo de anotación del usuario en un export (`annotation/<doc>/<usuario>.zip`); sin interpretar ningún contenido más que para la huella semántica."""
    out: dict[str, dict] = {}
    with zipfile.ZipFile(zip_ruta) as z:
        proy, _ = leer_proyecto(z.read("exportedproject.json"))
        estados = {d["name"]: d.get("state") for d in proy.get("annotation_documents", []) if d.get("user") == usuario}
        for n in z.namelist():
            p = n.split("/")
            if len(p) == 3 and p[0] == "annotation" and p[2] == f"{usuario}.zip":
                datos = z.read(n)
                with zipfile.ZipFile(io.BytesIO(datos)) as zi:
                    xmi = zi.read(next(m for m in zi.namelist() if m.endswith(".xmi")))
                out[p[1]] = {"zip_sha": hashlib.sha256(datos).hexdigest(), "xmi_sha": hashlib.sha256(xmi).hexdigest(), "sem": huella_semantica(xmi), "estado": estados.get(p[1])}
    return out


def cambios(r1: dict, r2: dict, lista: set[str]) -> dict:
    """Documentos cuyo contenido de capas cambió entre la ronda 1 y la 2: dentro y fuera de la lista, y los de la lista sin cambio."""
    docs = sorted(set(r1) | set(r2))
    cambio = {d for d in docs if r1.get(d, {}).get("sem") != r2.get(d, {}).get("sem")}
    return {"dentro": sorted(cambio & lista), "fuera": sorted(cambio - lista), "lista_sin_cambio": sorted(lista - cambio),
            "ruido_de_serializacion": sorted(d for d in docs if r1.get(d, {}).get("xmi_sha") != r2.get(d, {}).get("xmi_sha") and d not in cambio)}


def _escribir_zip(miembros: dict[str, bytes], destino: Path) -> str:
    destino.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for n in sorted(miembros):
            zi = zipfile.ZipInfo(n, FECHA_FIJA)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, miembros[n])
    return hashlib.sha256(destino.read_bytes()).hexdigest()


def _miembros(zip_ruta: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(zip_ruta) as z:
        return {n: z.read(n) for n in z.namelist() if not n.endswith("/")}


def sustituir(zip_ronda1: Path, zip_ronda2: Path, usuario: str, docs: list[str], destino_zip: Path, destino_csv: Path) -> dict:
    """ZIP derivado = la ronda 2 con, para cada documento de `docs`, el archivo de anotación del usuario (y su copia `.ser`, si hay) de la ronda 1. NO modifica los ZIP originales."""
    originales = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (zip_ronda1, zip_ronda2)}
    if Path(destino_zip).resolve() in {Path(zip_ronda1).resolve(), Path(zip_ronda2).resolve()}:
        raise RondasInvalidas("el destino no puede ser uno de los ZIP originales")
    m1, m2 = _miembros(zip_ronda1), _miembros(zip_ronda2)
    a1, a2 = anotaciones(zip_ronda1, usuario), anotaciones(zip_ronda2, usuario)
    faltan = [d for d in docs if d not in a1]
    if faltan:
        raise RondasInvalidas(f"{len(faltan)} documento(s) a sustituir no están en la ronda 1: {faltan[:3]}")
    derivado = dict(m2)
    for d in docs:
        for base, ext in (("annotation", "zip"), ("annotation_ser", "ser")):
            n = f"{base}/{d}/{usuario}.{ext}"
            if n in m1:
                derivado[n] = m1[n]
            elif n in derivado and base == "annotation_ser":
                del derivado[n]                                             # no queda una copia serializada de la ronda 2 que contradiga al XMI de la ronda 1
    sha_derivado = _escribir_zip(derivado, destino_zip)
    assert {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in originales} == originales      # los originales no cambiaron
    filas = []
    for d in sorted(a2):
        usa_r1 = d in set(docs)
        filas.append([d, "ronda1" if usa_r1 else "ronda2", (a1[d] if usa_r1 else a2[d])["zip_sha"], a2[d]["zip_sha"], a1.get(d, {}).get("zip_sha", ""),
                      "cambió fuera de la lista: se usa la versión de la ronda 1" if usa_r1 else ""])
    destino_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(destino_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["documento", "version_usada", "sha256_anotacion_usada", "sha256_ronda2", "sha256_ronda1", "motivo"])
        w.writerows(filas)
    return {"sustituidos": len(docs), "documentos": len(a2), "sha256_zip_derivado": sha_derivado, "sha256_zip_ronda1": originales[zip_ronda1], "sha256_zip_ronda2": originales[zip_ronda2]}


def excluir_documentos(zip_in: Path, usuario: str, docs: list[str], zip_out: Path) -> dict:
    """Decisión 5: ZIP derivado sin las anotaciones del usuario en `docs` (casos ambiguos que quedaron en la ronda 2). El original no se modifica."""
    if Path(zip_out).resolve() == Path(zip_in).resolve():
        raise RondasInvalidas("el destino no puede ser el ZIP original")
    antes = hashlib.sha256(Path(zip_in).read_bytes()).hexdigest()
    m = _miembros(zip_in)
    quitar = {f"{b}/{d}/{usuario}.{e}" for d in docs for b, e in (("annotation", "zip"), ("annotation_ser", "ser"))}
    derivado = {n: b for n, b in m.items() if n not in quitar}
    sha = _escribir_zip(derivado, zip_out)
    assert hashlib.sha256(Path(zip_in).read_bytes()).hexdigest() == antes
    return {"excluidos": len(docs), "sha256_zip_derivado": sha}
