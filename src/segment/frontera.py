"""Frontera entre el preámbulo (considerandos) y la parte dispositiva de un acto normativo.

Corrige un fallo de la columna `seccion` (docs/decisiones/fiabilidad_metadato_seccion.md): el segmentador pasaba a «considerandos» al ver un encabezado explícito y solo volvía a «dispositivo» con una
fórmula resolutiva escrita en MAYÚSCULAS al inicio de línea (RESUELVE, EXPIDE, ACUERDA, DECRETA). Con «Resuelve:», con «Expide la siguiente ley» o con la fórmula al final de una línea, todo lo que seguía quedaba como considerandos
(31 de 92 documentos de train con más del 80 % de sus fragmentos como considerandos, incluidas la LOT y el Reglamento General).

Definición (decisión de la investigadora, 2026-11-09): **considerandos = todo lo anterior a la fórmula resolutiva**. Si no hay fórmula reconocible, la frontera es el primer «Artículo 1 / Primero / Único», pero solo
cuando antes hay considerandos reconocibles (CONSIDERANDO, VISTOS, ANTECEDENTES o un «Que,»): sin esa evidencia no se asume preámbulo y no hay frontera.

Esta función solo mira posiciones: devuelve un número de línea, un desplazamiento de carácter y el criterio usado; nunca devuelve texto.
"""
from __future__ import annotations

import re

from .segmentador import RE_QUE, RE_SEC_CONSIDERANDO

# Fórmula al inicio de línea, sin distinguir mayúsculas («Resuelve:», «Expide la siguiente ley»).
RE_FORMULA_INICIO = re.compile(r"^(?:RESUELVEN?|EXPIDEN?|ACUERDAN?|DECRETAN?)\b", re.I)
# Fórmula al FINAL de una línea («…en ejercicio de sus atribuciones, RESUELVE:»): solo en mayúsculas, para no confundirla con prosa.
RE_FORMULA_FIN = re.compile(r"\b(?:RESUELVEN?|EXPIDEN?|ACUERDAN?|DECRETAN?)\s*[:\.]?\s*$")
# Primer artículo del propio acto.
RE_ARTICULO_UNO = re.compile(r"^Art(?:[íi]culo|\.)\s*(?:1|Primero|[ÚU]nico)\b", re.I)


def frontera_resolutiva(texto: str) -> tuple[int | None, int | None, str | None]:
    """(línea, desplazamiento de carácter, criterio) donde empieza la parte dispositiva, o (None, None, None) si no se puede decidir.
    `criterio`: «formula» (fórmula resolutiva al inicio de línea), «formula_fin» (la fórmula termina la línea; la frontera es la línea siguiente) o «articulo_1»."""
    lineas = texto.split("\n")
    inicios, pos = [], 0
    for ln in lineas:
        inicios.append(pos)
        pos += len(ln) + 1
    hay_considerandos = False
    primer_articulo = None
    for i, ln in enumerate(lineas):
        p = ln.strip()
        if not p:
            continue
        if RE_SEC_CONSIDERANDO.match(p) or RE_QUE.match(p):
            hay_considerandos = True
            continue
        if not hay_considerandos:
            continue
        if RE_FORMULA_INICIO.match(p):
            return i, inicios[i], "formula"
        if RE_FORMULA_FIN.search(p) and len(p.split()) > 1:
            j = i + 1
            return (j, inicios[j] if j < len(lineas) else len(texto), "formula_fin")
        if primer_articulo is None and RE_ARTICULO_UNO.match(p):
            primer_articulo = i
    if primer_articulo is not None:
        return primer_articulo, inicios[primer_articulo], "articulo_1"
    return None, None, None


def reasignar_seccion(seccion_actual: str, char_start: int, frontera_char: int | None) -> str:
    """Corrige la sección de un fragmento ya segmentado SIN volver a segmentar: antes de la frontera es «considerandos» y desde la frontera «dispositivo».
    Los anexos no se tocan, y sin frontera (None) la sección queda como está."""
    if frontera_char is None or seccion_actual == "anexo":
        return seccion_actual
    return "considerandos" if char_start < frontera_char else "dispositivo"
