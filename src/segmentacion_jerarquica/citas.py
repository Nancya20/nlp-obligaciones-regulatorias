"""Cómo distinguir un rótulo de artículo de una CITA a un artículo de otra norma (el parser la aplica por defecto; se desactiva con `construir_arbol(..., distinguir_citas=False)`).

Caso real (Código de Ética, Art. 18 literal g): el PDF corta la línea «…de acuerdo al / Art. 41 de la Ley Orgánica de la Contraloría General del Estado.» y la limpieza,
al ver «Art. 41» al comienzo de línea, abre un párrafo nuevo; el parser creaba un falso `art-41` y los literales h) e i) colgaban de él. No está en considerandos, así que la
regla de la fórmula resolutiva no lo cubre.

Un rótulo propio de artículo lleva puntuación tras el número («Art. 5.-», «Artículo 5.-», «Art. 5. -», «Artículo 5:») o está solo en su línea. Una cita no: «Art. 41 de la Ley…».
Regla propuesta. La línea es una CITA si no tiene puntuación tras el número Y se cumple al menos una de:
  - `remision_a_otra_norma`: tras el número sigue «de la/el/los/las/esta/este…», «del», «y siguientes», «al <n>», «numeral», «literal», «inciso»;
  - `linea_previa_sin_cierre`: la línea anterior no termina en puntuación de cierre y termina en minúscula (la oración sigue; no es un título en mayúsculas).
Además se informa, sin decidir con ella, `rompe_la_secuencia` (el número no es el siguiente al último artículo propio, con salto de hasta 3).
"""
from __future__ import annotations

import re

_RE_NUMERO = re.compile(r"^Art(?:[íi]culo|\.)\s*(\d+)([A-Za-z]{0,2})\b")
_RE_PUNTUACION = re.compile(r"^Art(?:[íi]culo|\.)\s*\d+[A-Za-z0-9]*\s*[\.\-–—:]")
_RE_REMISION = re.compile(
    r"^Art(?:[íi]culo|\.)\s*\d+[A-Za-z0-9]*\s+(?:de\s+(?:la|el|los|las|esta|este|dicha|dicho|ese|esa)\b|del\b|y\s+(?:siguientes|\d+)|al\s+\d+|numerales?\b|literales?\b|incisos?\b)",
    re.I)
_CIERRE = re.compile(r"[\.\:\;\?\!\"”’»)\]]\s*$")
_TERMINA_EN_MINUSCULA = re.compile(r"[a-záéíóúñ]\s*$")


def es_cita_de_articulo(linea: str, previa: str | None, ultimo_articulo: int | None = None) -> tuple[bool, list[str]]:
    """(¿es una cita?, razones). `linea` empieza con un rótulo de artículo; `previa` es la línea anterior del texto limpio."""
    razones: list[str] = []
    sin_puntuacion = not _RE_PUNTUACION.match(linea)
    if sin_puntuacion and _RE_REMISION.match(linea):
        razones.append("remision_a_otra_norma")
    if sin_puntuacion and previa and not _CIERRE.search(previa) and _TERMINA_EN_MINUSCULA.search(previa):
        razones.append("linea_previa_sin_cierre")
    m = _RE_NUMERO.match(linea)
    if m and ultimo_articulo is not None and not ultimo_articulo + 1 <= int(m.group(1)) <= ultimo_articulo + 3:
        razones.append("rompe_la_secuencia")
    return bool({"remision_a_otra_norma", "linea_previa_sin_cierre"} & set(razones)), razones
