"""Extracción de fechas en español desde texto y nombres de archivo.

Distingue tres cosas que NO son lo mismo:
  - fecha de publicación en el Registro Oficial (RO): solo se acepta como tal si es un membrete
    (repetido en varias páginas, o al inicio de la primera página). Una mención "publicada en el
    Registro Oficial No. X de <fecha>" dentro del texto es la CITA de otra norma y no cuenta.
  - fecha de expedición: "Dado en Quito … el <fecha>", línea "Quito, <fecha>" o firma electrónica.
  - fecha en el nombre del archivo (solo si trae día, mes y año completos).
"""
from __future__ import annotations

import datetime as dt
import re
from collections import defaultdict

MESES = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7,
         "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11,
         "diciembre": 12}
ABREV = {"ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6, "jul": 7, "ago": 8,
         "sep": 9, "sept": 9, "set": 9, "oct": 10, "nov": 11, "dic": 12}
_MES = "|".join(sorted(MESES, key=len, reverse=True))
_ABR = "|".join(sorted(ABREV, key=len, reverse=True))

# (nombre, regex, es_solo_nombre_de_archivo)
_PATRONES = [
    ("dias_del_mes", re.compile(rf"(?<!\d)(\d{{1,2}})\s+d[ií]as?\s+del\s+mes\s+de\s+({_MES})\s+(?:de|del)\s+(\d{{4}})", re.I), False),
    ("d_mes_a", re.compile(rf"(?<!\d)(\d{{1,2}})\s*(?:º|°|ro|er)?\s+de\s+({_MES})\s+(?:de|del)\s+(\d{{4}})", re.I), False),
    ("d_abrev_a", re.compile(rf"(?<![A-Za-z0-9])(\d{{1,2}})[-/ .]?({_ABR})[a-z]*\.?[-/ .,]*(\d{{4}})(?!\d)", re.I), False),
    ("iso", re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)"), False),
    ("dmy", re.compile(r"(?<!\d)(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})(?!\d)"), False),
    ("compacto_dmy", re.compile(r"(?<!\d)(\d{2})(\d{2})((?:19|20)\d{2})(?!\d)"), True),
]


def _fecha(a: int, m: int, d: int, min_anio: int, max_fecha: dt.date) -> dt.date | None:
    try:
        f = dt.date(a, m, d)
    except ValueError:
        return None
    if f.year < min_anio or f > max_fecha:
        return None
    return f


def buscar_fechas(texto: str, max_fecha: dt.date, min_anio: int = 1990,
                  es_nombre_archivo: bool = False) -> list[dict]:
    """Todas las fechas plausibles, en orden de aparición. Cada una: fecha, inicio, fin, patron."""
    out: list[dict] = []
    for nombre, rx, solo_archivo in _PATRONES:
        if solo_archivo and not es_nombre_archivo:
            continue
        for m in rx.finditer(texto):
            g = m.groups()
            if nombre in ("dias_del_mes", "d_mes_a"):
                f = _fecha(int(g[2]), MESES[g[1].lower()], int(g[0]), min_anio, max_fecha)
            elif nombre == "d_abrev_a":
                f = _fecha(int(g[2]), ABREV[g[1].lower()], int(g[0]), min_anio, max_fecha)
            elif nombre == "iso":
                f = _fecha(int(g[0]), int(g[1]), int(g[2]), min_anio, max_fecha)
            else:  # dmy y compacto_dmy: en Ecuador es día/mes/año
                f = _fecha(int(g[2]), int(g[1]), int(g[0]), min_anio, max_fecha)
            if f is not None:
                out.append({"fecha": f, "inicio": m.start(), "fin": m.end(), "patron": nombre})
    # un mismo texto puede casar con dos patrones (p. ej. iso y dmy): se conserva el de mayor cobertura
    out.sort(key=lambda x: (x["inicio"], -(x["fin"] - x["inicio"])))
    dedup: list[dict] = []
    for c in out:
        if dedup and c["inicio"] < dedup[-1]["fin"]:
            continue
        dedup.append(c)
    return dedup


# ------------------------------------------------------------------ Registro Oficial (membrete)
_RO = re.compile(r"(?:Registro\s+Oficial|R\.\s?O\.)", re.I)
_TIPO_EDICION = re.compile(
    r"(?:(Segundo|Tercer|Cuarto|Quinto)\s+)?(Suplemento|Edici[oó]n\s+Especial|Edici[oó]n\s+Constitucional)", re.I)
_NUM_EDICION = re.compile(r"(?:N[°ºo.]{0,2}\s*|Nro\.?\s*|No\.?\s*|n[uú]mero\s+)(\d{1,4})", re.I)
# cues que indican que "Registro Oficial ..." está CITANDO otra norma
_CITA = re.compile(r"(?:publicad[oa]s?|mediante|conforme|seg[uú]n|expedid[oa]s?|constante|dispuest[oa]|sancionad[oa]s?|"
                   r"en\s+el|del|de\s+la|en|Que|considerando|reformad[oa]s?|codificad[oa]s?)\s*[,:]?\s*$", re.I)


def _lineas_utiles(pagina: str) -> list[str]:
    return [" ".join(l.split()) for l in pagina.split("\n") if l.strip()]


def fecha_ro_membrete(paginas: list[str], max_fecha: dt.date, max_paginas: int = 15) -> list[dict]:
    """Candidatos a fecha de publicación en el RO, ordenados de mayor a menor confianza.

    alta  = la misma fecha aparece en un membrete de >= 2 páginas, o en las primeras 12 líneas de
            la página 1 con la mención al inicio de línea.
    media = mención aislada en el cuerpo (casi siempre es la cita de otra norma; NO se usa como fecha).
    """
    hallazgos: dict[dt.date, dict] = defaultdict(lambda: {"paginas": set(), "pagina1_cabecera": False,
                                                          "tipo": None, "num": None, "evidencia": ""})
    for nro, pag in enumerate(paginas[:max_paginas], start=1):
        lineas = _lineas_utiles(pag)
        for k, linea in enumerate(lineas):
            m = _RO.search(linea)
            if not m or len(linea) > 260:
                continue
            prefijo = linea[:m.start()].strip()
            previa = lineas[k - 1][-40:] if k > 0 else ""
            if _CITA.search(prefijo) or (not prefijo and _CITA.search(previa)) or re.match(r"(?i)que\b", linea):
                continue                        # es la cita de otra norma
            bloque = " ".join(lineas[k:k + 2])
            fs = [f for f in buscar_fechas(bloque, max_fecha) if f["inicio"] >= m.start() - 60]
            if not fs:
                continue
            f = min(fs, key=lambda x: abs(x["inicio"] - m.end()))
            h = hallazgos[f["fecha"]]
            h["paginas"].add(nro)
            if nro == 1 and k < 12 and len(prefijo) <= 40:
                h["pagina1_cabecera"] = True
            if not h["evidencia"]:
                tipo = _TIPO_EDICION.search(bloque)
                num = _NUM_EDICION.search(bloque[m.end():f["inicio"]])   # bloque empieza con `linea`: mismas coordenadas
                h["tipo"] = " ".join(x for x in tipo.groups() if x) if tipo else None
                h["num"] = num.group(1) if num else None
                h["evidencia"] = bloque[:160]
    out = []
    for fecha, h in hallazgos.items():
        alta = len(h["paginas"]) >= 2 or h["pagina1_cabecera"]
        out.append({"fecha": fecha, "confianza": "alta" if alta else "media", "n_paginas": len(h["paginas"]),
                    "edicion_tipo": h["tipo"], "edicion_numero": h["num"], "evidencia": h["evidencia"]})
    out.sort(key=lambda c: (c["confianza"] != "alta", -c["n_paginas"], c["fecha"]))
    return out


# ------------------------------------------------------------------ expedición
_OPERATIVO = re.compile(r"\b(?:RESUELVE|EXPIDE|ACUERDA|DECRETA|RESUELVEN)\b")
_DADO_EN = re.compile(r"Dado\s+en\b", re.I)
_QUITO_LINEA = re.compile(r"^\s*(?:Quito|Guayaquil|Cuenca)(?:,\s*D\.\s?M\.?)?,?\s*(?:a\s+)?(?=\d)", re.I)
_FIRMA = re.compile(r"Fecha:\s*(\d{4}-\d{2}-\d{2})\s+\d{2}:\d{2}")


def fechas_expedicion(paginas: list[str], max_fecha: dt.date) -> list[dict]:
    """[{fecha, origen}] en orden de prioridad: dado_en > quito_linea > firma_electronica."""
    out: list[dict] = []
    # 1) "Dado en Quito … el <fecha>": el primero a partir de la parte resolutiva
    pag_operativa = next((i for i, p in enumerate(paginas) if _OPERATIVO.search(p)), 0)
    cands = []
    for i, p in enumerate(paginas):
        plano = " ".join(p.split())
        for m in _DADO_EN.finditer(plano):
            fs = buscar_fechas(plano[m.end(): m.end() + 170], max_fecha)
            if fs:
                cands.append((i, fs[0]["fecha"]))
    if cands:
        despues = [c for c in cands if c[0] >= pag_operativa]
        out.append({"fecha": (despues or cands)[0][1], "origen": "dado_en"})
    # 2) línea "Quito, D.M., <fecha>" en la primera o la última página con texto
    con_texto = [p for p in paginas if p.strip()]
    for p in (con_texto[:1] + con_texto[-1:]):
        for linea in _lineas_utiles(p)[:30] + _lineas_utiles(p)[-30:]:
            if _QUITO_LINEA.match(linea):
                fs = buscar_fechas(linea, max_fecha)
                if fs:
                    out.append({"fecha": fs[0]["fecha"], "origen": "quito_linea"}); break
        else:
            continue
        break
    # 3) firma electrónica (en las últimas 2 páginas con texto; se toma la última firma)
    firmas = []
    for p in con_texto[-2:]:
        for m in _FIRMA.finditer(p):
            fs = buscar_fechas(m.group(1), max_fecha)
            if fs:
                firmas.append(fs[0]["fecha"])
    if firmas:
        out.append({"fecha": max(firmas), "origen": "firma_electronica"})
    return out


# ------------------------------------------------------------------ encabezado estructurado de Lexis
_LEX_PUB = re.compile(r"Fecha\s+de\s+publicaci[oó]n:\s*(\d{4}-\d{2}-\d{2})", re.I)
_LEX_MOD = re.compile(r"Fecha\s+de\s+[uú]ltima\s+modificaci[oó]n:\s*(\d{4}-\d{2}-\d{2})", re.I)
_LEX_TIPO = re.compile(r"Tipo\s+publicaci[oó]n:\s*([^\n]{3,60})", re.I)
_LEX_NUM = re.compile(r"N[uú]mero\s+de\s+publicaci[oó]n:\s*(\d{1,4})", re.I)


def cabecera_lexis(paginas: list[str], max_fecha: dt.date) -> dict | None:
    """Los PDF de Lexis traen 'Fecha de publicación: AAAA-MM-DD', 'Tipo publicación: Registro Oficial
    Suplemento' y 'Número de publicación: N' en la primera página: es la fuente más fiable del RO."""
    cab = chr(10).join(paginas[:2])
    m = _LEX_PUB.search(cab)
    if not m:
        return None
    f = buscar_fechas(m.group(1), max_fecha)
    if not f:
        return None
    mod = _LEX_MOD.search(cab)
    fmod = buscar_fechas(mod.group(1), max_fecha) if mod else []
    tipo, num = _LEX_TIPO.search(cab), _LEX_NUM.search(cab)
    return {"fecha": f[0]["fecha"], "tipo": tipo.group(1).strip() if tipo else None,
            "numero": num.group(1) if num else None, "ultima_modificacion": fmod[0]["fecha"] if fmod else None}
