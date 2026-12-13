"""Índice Mensual de Legislación del Registro Oficial -> manifiesto de normas (emisor, título, número, edición, fecha oficial).

El Índice Mensual (un PDF por mes) agrupa las normas por institución emisora y cita, en cada una, la edición del RO y la fecha de
publicación. Con él se sabe QUÉ normas publicaron ARCOTEL, MINTEL y la SCE y en qué fecha oficial, sin bajar ninguna edición completa.
La fecha de publicación que sale de aquí es la fecha canónica para los splits.

Todo es heurístico y conserva el texto original de cada entrada (`texto_entrada`) para auditarlo.
"""
from __future__ import annotations

import datetime as dt
import re
import unicodedata
from pathlib import Path

MESES = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7, "agosto": 8, "septiembre": 9,
         "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12}
ORDINALES = {"primer": 1, "segundo": 2, "tercer": 3, "cuarto": 4, "quinto": 5, "sexto": 6, "1er": 1, "2do": 2, "3er": 3, "4to": 4, "5to": 5}


def sin_tildes(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def _may(t: str) -> str:
    return sin_tildes(t).upper()


# ------------------------------------------------------------------ texto del PDF
def limpiar_texto(paginas: list[str]) -> str:
    """Une las páginas quitando la cabecera corrida ("6 -- Registro Oficial -- Indice Mensual de Legislación -- Febrero de 2015")
    y las palabras partidas con guion al final de línea (TELECOMUNI-\\nCACIONES)."""
    out = []
    for p in paginas:
        lineas = [ln for ln in p.splitlines() if not re.search(r"Registro\s+Oficial\s+--\s+Indice\s+Mensual", ln)
                  and not re.fullmatch(r"\s*(?:\d+\s*)?\s*", ln)]
        out.append("\n".join(lineas))
    txt = "\n".join(out)
    return re.sub(r"([A-Za-zÁÉÍÓÚÑáéíóúñ])-\s*\n\s*([a-záéíóúñA-ZÁÉÍÓÚÑ])", r"\1\2", txt)


# ------------------------------------------------------------------ encabezados y entradas
_ES_MAYUS = re.compile(r"^[A-ZÁÉÍÓÚÑ0-9][A-ZÁÉÍÓÚÑ0-9 ,.\-–/()&'\"“”]*$")


def _es_linea_mayus(s: str) -> bool:
    s = s.strip()
    return len(s) >= 3 and _ES_MAYUS.match(s) is not None and any(c.isalpha() for c in s)


def dividir_bloques(texto: str) -> list[tuple[str, list[str]]]:
    """[(encabezado de emisor, [entradas])]. Un encabezado es un bloque de líneas en MAYÚSCULAS que termina en «:»; una entrada
    empieza con un guion a inicio de línea y llega hasta la siguiente entrada o encabezado."""
    lineas = [ln.rstrip() for ln in texto.splitlines()]
    bloques: list[tuple[str, list[str]]] = []
    encabezado, entradas, actual = "(sin encabezado)", [], None
    i = 0
    while i < len(lineas):
        ln = lineas[i].strip()
        if not ln:
            i += 1
            continue
        if _es_linea_mayus(ln.rstrip(":")) or _es_linea_mayus(ln):
            # ¿bloque de mayúsculas que termina en «:»?
            j, partes = i, []
            while j < len(lineas) and lineas[j].strip() and _es_linea_mayus(lineas[j].strip().rstrip(":")) and len(partes) < 4:
                partes.append(lineas[j].strip())
                if lineas[j].strip().endswith(":"):
                    break
                j += 1
            if partes and partes[-1].endswith(":") and not partes[0].startswith(("-", "–")):
                if actual is not None:
                    entradas.append(actual)
                    actual = None
                if entradas:
                    bloques.append((encabezado, entradas))
                encabezado, entradas = re.sub(r"\s+", " ", " ".join(partes).rstrip(":")).strip(), []
                i = j + 1
                continue
        m = re.match(r"^[-–]\s*(.*)$", ln)
        if m:
            if actual is not None:
                entradas.append(actual)
            actual = m.group(1)
        elif actual is not None:
            actual += " " + ln
        i += 1
    if actual is not None:
        entradas.append(actual)
    if entradas:
        bloques.append((encabezado, entradas))
    return bloques


_FECHA = re.compile(r"(\d{1,2})\s+de\s+([A-Za-záéíóúñ]+)\s+(?:de\s+)?(\d{4})")
_ORD = r"(?:Primer|Segundo|Tercer|Cuarto|Quinto|Sexto|1er|2do|3er|4to|5to)\.?\s+(?:Spto|Suplemento)\.?\s*"
# Variantes reales: "Tercer Spto. RO 439 miércoles 18 de febrero de 2015", "R.O. Segundo Spto. 296 lunes 24 de abril de 2023",
# "RO Spto. 446 jueves…", "Edición Especial No. 261 jueves…", "EE 1430 Viernes 23 de febrero de 2024", "RO 435 martes 10 de febrero de 2015".
_CITA = re.compile(r"(" + _ORD + r")?"
                   r"(Edici[oó]n\s+Especial|Edic\.?\s+Especial|\bEE\b|R\.?\s?O\.?|Registro\s+Oficial)\.?\s*(?:No\.?\s*|N[º°o]\.?\s*)?"
                   r"(" + _ORD + r"|Spto\.?\s*|Suplemento\.?\s*)?(\d{1,4})?\s*(?:[a-záéíóúñ]+\s+)?(\d{1,2})\s+de\s+([A-Za-záéíóúñ]+)\s+(?:de\s+)?(\d{4})", re.I)


def fecha_iso(d: str, mes: str, a: str) -> str | None:
    try:
        return dt.date(int(a), MESES[sin_tildes(mes).lower()], int(d)).isoformat()
    except (KeyError, ValueError):
        return None


def parsear_entrada(texto: str) -> dict | None:
    """Título, número de la norma, tipo y número de edición del RO y fecha oficial de publicación de una entrada. None si no cita fecha."""
    t = re.sub(r"\s+", " ", texto).strip()
    citas = list(_CITA.finditer(t))
    if citas:
        c = citas[-1]
        antes = t[:c.start()].rstrip(" .-")
        es_esp = re.match(r"edic|ee$", c.group(2), re.I) is not None
        es_spto = bool(c.group(1) or c.group(3))
        ordinal = None
        for g in (c.group(1), c.group(3)):
            if g and re.match(r"[A-Za-z0-9]+", g) and ORDINALES.get(re.match(r"[A-Za-z0-9]+", g).group(0).lower()):
                ordinal = ORDINALES[re.match(r"[A-Za-z0-9]+", g).group(0).lower()]
        # Las entradas recientes marcan el suplemento DESPUÉS de la fecha: "… RO 161 martes 11 de noviembre de 2025. 6S" = Sexto Suplemento
        suf = re.match(r"\s*[.,;]?\s*(\d{1,2})?\s*S\b", t[c.end():])
        if suf and not es_esp:
            es_spto = True
            if suf.group(1):
                ordinal = int(suf.group(1))
        # ... y a veces ANTES de la cita: "Res. ARCOTEL-2025-0252. 6S RO 161 martes 11 de noviembre de 2025" (6S = Sexto Suplemento; «S» solo = Suplemento)
        pre = re.search(r"(?<=[\s.])(\d{1,2})?S$", antes)
        if pre and not es_esp:
            es_spto = True
            if pre.group(1):
                ordinal = int(pre.group(1))
            antes = antes[:pre.start()].rstrip(" .-")
        tipo = "edicion_especial" if es_esp else ("suplemento" if es_spto else "registro_oficial")
        numero_ed = int(c.group(4)) if c.group(4) else None
        fecha = fecha_iso(c.group(5), c.group(6), c.group(7))
    else:
        fs = list(_FECHA.finditer(t))
        if not fs:
            return None
        f = fs[-1]
        antes, tipo, ordinal, numero_ed = t[:f.start()].rstrip(" .-"), "registro_oficial", None, None
        fecha = fecha_iso(f.group(1), f.group(2), f.group(3))
    if fecha is None:
        return None
    # número de la norma: lo que sigue a la última mención "Res." / "Acuerdo" / "Resolución" antes de la cita
    num = ""
    for m in re.finditer(r"(?:Res\.|Resoluci[oó]n|Acuerdo(?:\s+Ministerial)?|Acdo\.|A\.M\.|Ac\.|Decreto(?:\s+Ejecutivo)?|Dec\.|Oficio|Circular)\s*(?:No\.?\s*|N[º°]\.?\s*)?([A-Z0-9][\w\-–./]*(?:\s?[-–]\s?[\w./]+)*)", antes):
        num = m.group(1).strip(" .,;")
    if re.fullmatch(r"R\.?\s?O\.?|SPTO\.?|EE", num, re.I):       # «Res. R.O. …»: lo que sigue es la cita, no el número
        num = ""
    return {"titulo": antes, "numero_norma": num, "tipo_edicion": tipo, "suplemento_orden": ordinal, "numero_edicion": numero_ed, "fecha_publicacion": fecha}


# ------------------------------------------------------------------ emisor y selección
def emisor_de_encabezado(h: str) -> tuple[str, str]:
    """(emisor enumerado, detalle). ARCOTEL, MINTEL y SCE son los objetivos; los predecesores y los demás quedan como 'otro'."""
    m = _may(re.sub(r"\s+", " ", h))
    if re.search(r"REGULACION Y CONTROL DE LAS TELECOMUNICACIONES|\bARCOTEL\b", m):
        return "ARCOTEL", "ARCOTEL"
    # el encabezado del MINTEL se parte en dos líneas y a veces solo sobrevive la segunda mitad; también hay erratas ("TELECOMUNICCIONES")
    if re.search(r"MINISTERIO DE TELECOM|TELECOMUNICACIONES Y DE (?:LA )?SOCIEDAD DE LA INFORMACION|^SOCIEDAD DE LA INFORMACION$|\bMINTEL\b", m):
        return "MINTEL", "MINTEL"
    if re.search(r"JUNTA DE REGULACION.*PODER DE(?:L)? MERCADO", m):
        return "SCE", "SCE-Junta de Regulación"          # regula el mercado junto a la Superintendencia: mismo dominio (competencia)
    if re.search(r"SUPERINTENDENCIA DE CONTROL DE(?:L)? PODER DE(?:L)? MERCADO|SUPERINTENDENCIA DE COMPETENCIA ECONOMICA|^COMPETENCIA ECONOMICA$|"
                 r"^REGULACION Y CONTROL DEL PODER DEL MERCADO$|\bSCPM\b", m):
        return "SCE", "SCE"
    if re.search(r"CONSEJO NACIONAL DE TELECOMUNICACIONES", m):
        return "otro", "CONATEL"
    if re.search(r"SECRETARIA NACIONAL DE TELECOMUNICACIONES", m):
        return "otro", "SENATEL"
    if re.search(r"SUPERINTENDENCIA DE TELECOMUNICACIONES", m):
        return "otro", "SUPERTEL"
    return "otro", m[:60]


_TEMA_TELECOM = re.compile(r"TELECOMUNICACION|RADIODIFUSION|ESPECTRO RADIOELECTRICO|SERVICIOS? DE TELEFONIA|SERVICIO MOVIL|SERVICIOS? PORTADORES?|"
                           r"TELEVISION (?:PAGADA|ABIERTA|RESTRINGIDA)|INTERCONEXION|ROAMING|FRECUENCIAS? RADIOELECTRICA|INFRAESTRUCTURA (?:FISICA )?DE TELECOM|"
                           r"\bARCOTEL\b|\bMINTEL\b|SOCIEDAD DE LA INFORMACION")
_TEMA_COMPETENCIA = re.compile(r"PODER DE MERCADO|PODER DEL MERCADO|MERCADOS? RELEVANTES?|COMPETENCIA DESLEAL|CONCENTRACIONES? ECONOMICAS?|"
                               r"PRACTICAS RESTRICTIVAS|ABUSO DE (?:PODER|POSICION)|COMPETENCIA ECONOMICA|SUPERINTENDENCIA DE CONTROL DEL PODER")


def motivo_seleccion(emisor: str, titulo: str) -> str | None:
    """'emisor' si lo publica ARCOTEL, MINTEL o la SCE; 'palabra_clave' si otro emisor publica algo del sector; None si no interesa."""
    if emisor in ("ARCOTEL", "MINTEL", "SCE"):
        return "emisor"
    t = _may(titulo)
    if _TEMA_TELECOM.search(t) or _TEMA_COMPETENCIA.search(t):
        return "palabra_clave"
    return None


_GENERAL = re.compile(r"^(?:SE\s+)?(?:EXPID|REFORM|DEROG|ESTABLEC|APRU?EB|CODIFIC|SUSTITU|AGREG|INCLU|EMIT|REGUL|ACTUALIZ|MODIFIC|NORMA|REGLAMENTO|INSTRUCTIVO|LEY|"
                      r"CONFORM|CREASE|CREAN|FIJ|DICTA|MANTIEN)", re.I)
_INDIVIDUAL = re.compile(r"^(?:SE\s+)?(?:DELEG|DESIGN|OTORG|RENUEV|AUTORIZ|CONCED|DECLAR|ACEPT|NIEG|INADMIT|CONFIRM|REVOC|ENCARG|SUBROG|NOMBR|"
                         r"TERMIN|ADJUDIC|PRORROG|ACREDIT|EXTIN|CANCEL|RATIFIC|ARCHIV|SANCION|REMUEV|AVOC|AVOQU|ACOG|AGRADEC|DISPON|DEJ|ADMIT)", re.I)


def naturaleza(titulo: str) -> str:
    """Por el primer verbo del resumen del RO: 'general' (expide, reforma, deroga, establece, aprueba…), 'individual' (delega, designa,
    otorga, renueva, declara…) o 'indeterminada'. Solo sirve para estimar el universo por año; no clasifica documentos."""
    t = sin_tildes(titulo.strip()).upper()
    if _INDIVIDUAL.match(t):
        return "individual"
    if _GENERAL.match(t):
        return "general"
    return "indeterminada"


def parsear_indice_texto(texto: str, archivo: str) -> list[dict]:
    """Entradas del índice (todas, con su encabezado) con emisor y motivo de selección."""
    filas = []
    for enc, entradas in dividir_bloques(texto):
        emisor, detalle = emisor_de_encabezado(enc)
        for e in entradas:
            p = parsear_entrada(e)
            if p is None:
                continue
            filas.append({"encabezado": enc, "emisor": emisor, "emisor_detalle": detalle, **p,
                          "naturaleza": naturaleza(p["titulo"]), "motivo_seleccion": motivo_seleccion(emisor, p["titulo"]),
                          "indice": archivo, "texto_entrada": re.sub(r"\s+", " ", e).strip()[:600]})
    return filas


def texto_pdf(ruta: Path) -> str:
    import fitz
    with fitz.open(ruta) as d:
        return limpiar_texto([p.get_text() for p in d])
