"""Normalización del texto extraído y construcción del texto base de cada documento.

El texto limpio es la BASE de todos los offsets: los fragmentos, la herramienta de anotación
y las predicciones de los modelos usan posiciones de caracteres sobre este mismo texto.
Un párrafo por línea ('\\n'); cada párrafo recuerda su página de origen.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

_LIGADURAS = {"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"}
# NO se usa NFKC: convertiría "º" en "o" y rompería "Nº".

# Las palabras de encabezado (Título, Capítulo, Disposición…) solo cuentan como estructura en
# MAYÚSCULAS, o en Título-caso con numeral/puntuación: si no, una línea que empiece con
# "Disposición" a mitad de frase se tomaría por un encabezado (caso real en ordenanzas escaneadas).
ESTRUCTURA = re.compile(
    r"^(?:(?i:Art(?:[íi]culo|\.))\s*\d"
    r"|(?:T[ÍI]TULO|CAP[ÍI]TULO|SECCI[ÓO]N|LIBRO|DISPOSICI[ÓO]N(?:ES)?|CONSIDERANDO|VISTOS|RESUELVE|EXPIDE|ACUERDA|DECRETA|RESUELVEN)\b"
    r"|(?:T[íi]tulo|Cap[íi]tulo|Secci[óo]n|Libro)\s+(?:[IVXLC]+|\d+|[ÚU]nic[oa]|Primer[oa]|Segund[oa]|Tercer[oa]|Cuart[oa]|Quint[oa])\b"
    r"|Disposici[óo]n(?:es)?\s+\w+(?:\s+\w+)?\s*[\.\-–—:]"
    r"|\d{1,3}[\.\)]\s"
    r"|[a-zñ]{1,2}\)\s"
    r"|[-•●▪–]\s"
    r"|(?i:PRIMERA|SEGUNDA|TERCERA|CUARTA|QUINTA|SEXTA|S[ÉE]PTIMA|OCTAVA|NOVENA|D[ÉE]CIMA\w*|[ÚU]NICA)\b\s*[\.\-–—:])")
_ETIQUETA_SOLA = re.compile(r"^Art(?:[íi]culo|\.)\s*\d+[A-Za-z0-9\.\-]*$", re.I)
_FINAL = re.compile(r"[\.\:\;\?\!]\s*[\"”’)\]]*$|\.\s*[-–—]$")
_PAGINA = re.compile(r"^(?:P[áa]g(?:ina)?\.?\s*)?\d{1,4}(?:\s*(?:de|/)\s*\d{1,4})?$", re.I)
_FIRMA = re.compile(r"^(?:Firmado electr[oó]nicamente|Documento firmado|Este documento (?:ha sido )?firmado|"
                    r"Fecha:\s*\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}|Validar (?:firma|documento)|www\.lexis|Lexis\s*S\.A)", re.I)
# Cabeceras y pies corridos del Registro Oficial en las páginas extraídas de sus ediciones (no son texto de la norma): fecha de la edición,
# «Registro Oficial - Sexto Suplemento Nº 161» / «Sexto Suplemento Nº 161 - Registro Oficial», carátula «Año III - Nº 713 - 23 páginas» y el colofón.
_DIA = r"(?:Lunes|Martes|Mi[eé]rcoles|Jueves|Viernes|S[aá]bado|Domingo)"
_CABECERA_RO = re.compile(rf"^(?:{_DIA},?\s+\d{{1,2}}\s+de\s+[A-Za-zñÑ]+\s+de\s+\d{{4}}"
                          r"|Registro\s+Oficial\s*[-–—]?\s*(?:(?:Edici[oó]n\s+Especial|Suplemento|\w+\s+Suplemento)\s*)?N[º°o.]*\s*\d+(?:\s+\d{1,3})?"
                          r"|(?:Edici[oó]n\s+Especial|Suplemento|\w+\s+Suplemento)\s+N[º°o.]*\s*\d+\s*[-–—]\s*Registro\s+Oficial(?:\s+\d{1,3})?"
                          r"|A[ñn]o\s+[IVXLC]+\s*[-–—]\s*N[º°o.]*\s*\d+\s*[-–—]\s*\d+\s+p[áa]ginas"
                          r"|www\.registroficial\.gob\.ec|Atenci[oó]n ciudadana|Telf\.?:.*|Ext\.?:\s*\d+|Quito:|Calle Ma[ñn]osca.*)$", re.I)


def normalizar_pagina(t: str) -> str:
    t = unicodedata.normalize("NFC", t.replace("\r", ""))
    for a, b in _LIGADURAS.items():
        t = t.replace(a, b)
    t = t.replace(chr(0xA0), " ").replace(chr(0xAD), "").replace(chr(0x200B), "")   # NBSP, guion suave, ancho cero
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", t)
    return t


def _clave_linea(l: str) -> str:
    return re.sub(r"\d+", "#", l.strip().lower())


def detectar_boilerplate(paginas: list[str], min_paginas: int = 4, frac: float = 0.4, frac_borde: float = 0.8) -> set[str]:
    """Líneas cortas que se repiten en >= 40 % de las páginas Y casi siempre en el borde de la página (membretes, pies, numeración).

    La condición de borde (>= 80 % de sus apariciones entre las 3 primeras o las 3 últimas líneas) evita tratar como membrete una palabra suelta
    de un párrafo justificado en columnas estrechas («de», «la», «Agencia»…), que se repite en muchas páginas pero está en medio del texto."""
    if len(paginas) < min_paginas:
        return set()
    cont: Counter = Counter()
    borde: Counter = Counter()
    total: Counter = Counter()
    for p in paginas:
        # se comparan con los espacios colapsados, igual que en construir_texto_limpio
        lineas = [s for s in (" ".join(l.split()) for l in p.split("\n")) if s]
        cont.update({_clave_linea(s) for s in lineas if len(s) <= 110})
        for i, s in enumerate(lineas):
            if len(s) <= 110:
                k = _clave_linea(s)
                total[k] += 1
                borde[k] += i < 3 or i >= len(lineas) - 3
    umbral = max(3, int(frac * len(paginas)))
    return {k for k, v in cont.items() if v >= umbral and k not in ("", "#") and borde[k] / total[k] >= frac_borde}


def _mayusculas(l: str) -> bool:
    letras = [c for c in l if c.isalpha()]
    return bool(letras) and sum(c.isupper() for c in letras) / len(letras) > 0.7


def _nuevo_parrafo(prev: str, nxt: str) -> bool:
    if ESTRUCTURA.match(nxt):
        return True
    if _FINAL.search(prev) and (nxt[:1].isupper() or nxt[:1].isdigit() or nxt[:1] in "¿¡\"“("):
        return True
    if len(prev) < 70 and _mayusculas(prev):
        return True
    if len(nxt) < 100 and _mayusculas(nxt) and len(nxt) > 3:
        return True
    return False


def construir_texto_limpio(paginas_crudas: list[str]) -> tuple[str, list[dict]]:
    """Devuelve (texto, parrafos) con parrafos=[{inicio, fin, pagina}] sobre el texto limpio."""
    paginas = [normalizar_pagina(p) for p in paginas_crudas]
    boiler = detectar_boilerplate(paginas)
    parrafos: list[tuple[str, int]] = []
    for nro, pag in enumerate(paginas, start=1):
        lineas = []
        for l in pag.split("\n"):
            s = " ".join(l.split())
            if not s or _PAGINA.match(s) or _FIRMA.match(s) or _CABECERA_RO.match(s) or (_clave_linea(s) in boiler and not ESTRUCTURA.match(s)):
                lineas.append(None)          # None = corte de bloque
                continue
            lineas.append(s)
        # Lexis: la etiqueta "Art. N" sale del PDF DESPUÉS de la primera línea del artículo, que
        # empieza con ".- Título.-"; se reubica al inicio ("Art. 1 .- Objeto.- …").
        for k in range(1, len(lineas)):
            if lineas[k] and _ETIQUETA_SOLA.match(lineas[k]) and lineas[k - 1] and re.match(r"^[\.\-–—]{1,2}\s", lineas[k - 1]):
                lineas[k - 1], lineas[k] = lineas[k] + " " + lineas[k - 1], None
        actual = ""
        for s in lineas + [None]:
            if s is None:
                if actual:
                    parrafos.append((actual, nro)); actual = ""
                continue
            if not actual:
                actual = s
            elif _nuevo_parrafo(actual, s):
                parrafos.append((actual, nro)); actual = s
            elif actual.endswith("-") and s[:1].islower():
                actual = actual[:-1] + s          # des-guionado de fin de línea
            else:
                actual = actual + " " + s
        if actual:
            parrafos.append((actual, nro))
    # un párrafo cortado por el salto de página se reúne con el siguiente
    unidos: list[tuple[str, int]] = []
    for txt, nro in parrafos:
        if unidos and not _FINAL.search(unidos[-1][0]) and txt[:1].islower() and not ESTRUCTURA.match(txt):
            unidos[-1] = (unidos[-1][0] + " " + txt, unidos[-1][1])
        else:
            unidos.append((txt, nro))
    texto_partes, mapa, pos = [], [], 0
    for txt, nro in unidos:
        mapa.append({"inicio": pos, "fin": pos + len(txt), "pagina": nro})
        texto_partes.append(txt)
        pos += len(txt) + 1
    return "\n".join(texto_partes), mapa
