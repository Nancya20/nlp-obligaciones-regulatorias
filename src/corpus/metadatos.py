"""Metadatos del inventario: tipo de documento, jerarquía, emisor, número, fechas, relaciones.

Todo es heurístico y cada campo deja su origen y confianza. Donde no se puede leer un dato NO se
adivina: queda vacío y el documento entra a la lista de pendientes para completarlo a mano.
Una fecha de publicación en el RO nunca se infiere del nombre del archivo si el texto la contradice.
"""
from __future__ import annotations

import datetime as dt
import re
import unicodedata

from .fechas import buscar_fechas, cabecera_lexis, fecha_ro_membrete, fechas_expedicion


def sin_tildes(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def _may(t: str) -> str:
    return sin_tildes(t).upper()


# (valor, regex sobre texto en MAYÚSCULAS sin tildes). Gana la coincidencia más temprana; en empate,
# la primera de la lista.
_JERARQUIAS = [
    ("constitucion", r"\bCONSTITUCION (?:DE LA REPUBLICA|POLITICA)"),
    ("ley_organica", r"\b(?:LEY ORGANICA|CODIGO ORGANICO)\b"),
    ("reglamento", r"\bREGLAMENTO\b"),
    ("acuerdo_ministerial", r"\bACUERDO (?:MINISTERIAL|N[O°º]|NRO|MINTEL|[0-9])"),
    ("decreto_ejecutivo", r"\bDECRETO (?:EJECUTIVO|N[O°º]|NRO|[0-9])"),
    ("resolucion", r"\b(?:RESOLUCION(?:ES)?|NORMA TECNICA|NORMA (?:DE|PARA|QUE|GENERAL)|NORMATIVA)\b"),
    ("ordenanza", r"\bORDENANZA\b"),
    ("ley_ordinaria", r"\b(?:LEY|CODIGO)\b"),
]
_JER_RX = [(v, re.compile(rx)) for v, rx in _JERARQUIAS]

# Nombre de archivo de una resolución de ARCOTEL: «ARCOTEL-2017-0056_RO965…», «005-05-ARCOTEL-2015_RO571…», «res_05-02so-arcotel-2026…».
# Sobre el nombre en mayúsculas sin tildes y con sus separadores originales. «ARCOTEL-CCON-…» (oficios y circulares) no coincide a propósito.
_RE_NOMBRE_RESOLUCION_ARCOTEL = re.compile(r"ARCOTEL[-_ ]\d{4}[-_ ]\d+|^\d{2,3}-\d{2}[A-Z]{0,2}-(?:ARCOTEL|_)|(?<!\d)\d{1,3}-\d{2}(?:SO|SE)-ARCOTEL")

_SUBCARPETA_JER = {"ordenenazas": "ordenanza", "ordenanzas": "ordenanza"}

_EMISORES = [
    ("ARCOTEL", r"AGENCIA DE REGULACION Y CONTROL DE LAS TELECOMUNICACIONES|\bARCOTEL\b"),
    ("CONATEL", r"CONSEJO NACIONAL DE TELECOMUNICACIONES|\bCONATEL\b"),
    ("MINTEL", r"MINISTERIO DE TELECOMUNICACIONES|\bMINTEL\b"),
    ("SENATEL", r"SECRETARIA NACIONAL DE TELECOMUNICACIONES|\bSENATEL\b"),
    ("SUPERTEL", r"SUPERINTENDENCIA DE TELECOMUNICACIONES|\bSUPERTEL\b"),
    ("ASAMBLEA NACIONAL", r"ASAMBLEA NACIONAL|FUNCION LEGISLATIVA|CONGRESO NACIONAL"),
    ("PRESIDENCIA DE LA REPUBLICA", r"PRESIDENT[EA] (?:CONSTITUCIONAL )?DE LA REPUBLICA|PRESIDENCIA DE LA REPUBLICA"),
    ("CORTE CONSTITUCIONAL", r"CORTE CONSTITUCIONAL"),
    ("CORTE NACIONAL DE JUSTICIA", r"CORTE NACIONAL DE JUSTICIA"),
    ("GAD / MUNICIPIO", r"GOBIERNO AUTONOMO DESCENTRALIZADO|CONCEJO (?:MUNICIPAL|METROPOLITANO)|MUNICIPIO|\bGAD\b"),
    ("SRI", r"SERVICIO DE RENTAS INTERNAS"),
    ("SCE", r"SUPERINTENDENCIA DE CONTROL DEL PODER DE MERCADO|SUPERINTENDENCIA DE COMPETENCIA ECONOMICA|JUNTA DE REGULACION Y CONTROL DEL PODER DE MERCADO|\bSCPM\b"),
    ("SUPERCIAS", r"SUPERINTENDENCIA DE COMPANIAS|\bSUPERCIAS\b"),
    ("MINISTERIO (OTRO)", r"MINISTERIO DE [A-Z ]{4,40}"),
]
_EMI_RX = [(v, re.compile(rx)) for v, rx in _EMISORES]

# Emisor enumerado (campo `emisor`); el detalle original se conserva en `emisor_detalle`.
EMISORES_ENUM = ("ARCOTEL", "MINTEL", "SCE", "SUPERCIAS", "SRI", "otro")


def emisor_enumerado(detalle: str | None) -> str:
    """ARCOTEL, MINTEL, SCE, SUPERCIAS, SRI u otro (CONATEL, SENATEL, SUPERTEL, Asamblea, GAD, cortes, desconocido…)."""
    return detalle if detalle in EMISORES_ENUM else "otro"


# Tema del documento por su encabezado (para asignar dominio cuando el emisor no basta: la LOT la expide la Asamblea).
_TEMA_COMPETENCIA = re.compile(r"PODER DE MERCADO|MERCADOS? RELEVANTES?|COMPETENCIA DESLEAL|CONCENTRACIONES? ECONOMICAS?|"
                               r"PRACTICAS RESTRICTIVAS|ABUSO DE (?:PODER|POSICION)|COMPETENCIA ECONOMICA")      # «operador económico» también es término de contratación pública
_TEMA_TELECOM = re.compile(r"TELECOMUNICACION|RADIODIFUSION|ESPECTRO RADIOELECTRICO|SERVICIOS? DE TELEFONIA|SERVICIO MOVIL|"
                           r"SERVICIOS? PORTADORES?|TELEVISION (?:PAGADA|ABIERTA|RESTRINGIDA)|INTERCONEXION|ROAMING|FRECUENCIAS? RADIOELECTRICA|"
                           r"REDES? (?:DE )?(?:FIBRA|TELECOM)|INFRAESTRUCTURA (?:FISICA )?DE TELECOM|TITULOS? HABILITANTES? DE TELECOM|"
                           r"\bARCOTEL\b|\bMINTEL\b")

_NUMEROS = [
    re.compile(r"\b(?:RES(?:OLUCION)?[-\s]*)?ARCOTEL[-\s]*\d{4}[-\s]*\d{2,4}(?:-[A-Z]{1,8})?\b"),
    re.compile(r"\b\d{1,4}-\d{1,3}-\d{0,3}-?CONATEL-\d{4}\b|\bTEL-\d+-\d+-CONATEL-\d{4}\b|\b\d{2,4}-\d{2}-CONATEL-\d{4}\b"),
    re.compile(r"\bMINTEL-[A-Z]{2,8}-\d{4}-\d{3,4}(?:-[A-Z])?\b"),
    re.compile(r"\b(?:RESOLUCION|ACUERDO(?: MINISTERIAL)?|DECRETO(?: EJECUTIVO)?|ORDENANZA)\s*(?:NO?[°º.]?|NRO\.?|NUMERO)\s*([0-9][\w\-./]{0,20})"),
]

_RELACIONES = [
    ("codificacion", r"\bCODIFICACION\b"),
    ("reforma", r"\b(?:REFORMA[S]?|REFORMATORIA|REFORMASE|SE REFORMA)\b"),
    ("deroga", r"\b(?:DEROGA|DEROGASE|DEROGATORIA|SUSTITUYESE)\b"),
]

# Se evalúan sobre el nombre con guiones/guiones bajos convertidos en espacios ("PROYECTO-DE-LEY" -> "PROYECTO DE LEY")
_TIPOS = [
    ("proyecto_normativo", r"\bPROYECTOS?\b|\bPROPUESTAS?\b|\bBORRADOR\b|\bV0\b|\bAUDI\w*NCIA\b|\bCOMPILACION\b|\bOBSERVACIONES\b"),
    ("sentencia", r"\bSENTENCIA\b|\bCASO N[O°º]"),
    ("informe_o_presentacion", r"\bINFORME\b|\bPRESENTACION\b|\bPPT\b|\bRESUMEN\b|\bCOMPARATIVO\b|\bPOLITICAS PUBLICAS\b|\bGUIA\b|\bMANUAL\b"),
    ("formulario_o_anexo", r"\bFORMULARIO\b|\bANEXO\b|\bMATRIZ\b|\bFORMATO\b"),
]
_TIPOS_RX = [(v, re.compile(rx)) for v, rx in _TIPOS]


# Autoridad que firma el acto (para clasificar las resoluciones descargadas de ARCOTEL por su TEXTO, no por su título)
_AUTORIDADES = [
    ("directorio", r"\bEL DIRECTORIO\b|DIRECTORIO DE LA AGENCIA"),
    ("direccion_ejecutiva", r"\bLA DIRECCION EJECUTIVA\b|\bEL DIRECTOR(?:A)? EJECUTIV[OA]\b|\bDIRECTOR(?:A)? EJECUTIV[OA]\b"),
    ("coord_juridica", r"COORDINACION GENERAL JURIDICA|COORDINADOR(?:A)? GENERAL JURIDIC"),
    ("admin_financiera", r"COORDINADOR(?:A)? GENERAL ADMINISTRATIV|DIRECCION ADMINISTRATIVA|DIRECTOR(?:A)? ADMINISTRATIV|TALENTO HUMANO|"
                         r"PLANIFICACION Y GESTION ESTRATEGICA|DIRECCION FINANCIERA"),
    ("coord_tecnica", r"COORDINACION TECNICA|COORDINADOR(?:A)? TECNIC"),
]
_AUT_RX = [(v, re.compile(rx)) for v, rx in _AUTORIDADES]


def _primero(rx_lista, texto: str):
    mejor = None
    for orden, (valor, rx) in enumerate(rx_lista):
        m = rx.search(texto)
        if m and (mejor is None or (m.start(), orden) < (mejor[1], mejor[2])):
            mejor = (valor, m.start(), orden, m.group(0))
    return mejor


def _cabecera(paginas: list[str], n_chars: int = 6000) -> str:
    txt = ""
    for p in paginas:
        if p.strip():
            txt += p + "\n"
        if len(txt) >= n_chars:
            break
    return txt[:n_chars]


def _cola(paginas: list[str], n_chars: int = 3000) -> str:
    for p in reversed(paginas):
        if p.strip():
            return p[-n_chars:]
    return ""


def extraer_metadatos(nombre: str, subcarpeta: str, paginas: list[str], max_fecha: dt.date) -> dict:
    cab = _cabecera(paginas)
    cola = _cola(paginas)
    cab_m = _may(cab[:1800])
    nom_m = _may(nombre)
    nom_sep = " " + re.sub(r"[-_.]+", " ", nom_m) + " "      # "resolucion_01-01so-arcotel" -> palabras separadas para \b
    sub_m = _may(subcarpeta)
    md: dict = {}

    # --- jerarquía (texto primero; nombre y subcarpeta como respaldo) ---
    hit = _primero(_JER_RX, cab_m)
    md["jerarquia_origen"] = "texto"
    if hit is None:
        hit = _primero(_JER_RX, nom_sep)
        md["jerarquia_origen"] = "nombre_archivo"
    jer = hit[0] if hit else None
    if jer is None:
        jer = next((v for k, v in _SUBCARPETA_JER.items() if k in sub_m.lower()), None)
        md["jerarquia_origen"] = "subcarpeta" if jer else "ninguna"
    md["jerarquia"] = jer or "indeterminada"
    md["denominacion"] = hit[3].strip() if hit else ""

    # --- tipo de documento (lo no normativo se detecta primero: su cabecera cita normas) ---
    contexto = " " + re.sub(r"[-_.]+", " ", f"{nom_m} {sub_m}") + " "
    tipo = None
    for valor, rx in _TIPOS_RX:
        if rx.search(contexto) or (valor in ("sentencia",) and rx.search(cab_m[:600])) or \
           (valor == "proyecto_normativo" and rx.search(cab_m[:400])):
            tipo = valor
            break
    if tipo is None and (sub_m.strip() == "TH" or re.search(r"\bCONTRATO DE CONCESION|\bTITULO HABILITANTE PARA", cab_m[:500])):
        tipo = "titulo_habilitante"
    if tipo is None:
        tipo = "norma" if md["jerarquia"] != "indeterminada" else "otro"
    md["tipo_documento"] = tipo

    # --- la jerarquía por el nombre prevalece sobre la denominación del texto en las resoluciones de ARCOTEL ---
    # La denominación que sale de la cabecera es la primera que aparece, y una resolución cita antes la Constitución, una ley o un reglamento
    # («ley_ordinaria», «constitucion» en una resolución del Directorio). Solo se corrige lo que el texto había fijado y solo en normas;
    # lo indeterminado y lo que no es norma (informes, proyectos, oficios) no se toca.
    # `jerarquia_original` es lo que fijó la lectura (texto, nombre o subcarpeta) y `jerarquia_corregida` el valor final; `jerarquia` se
    # mantiene igual a `jerarquia_corregida` para los consumidores existentes y `jerarquia_origen` dice de dónde salió el valor final.
    md["jerarquia_original"] = md["jerarquia"]
    if md["tipo_documento"] == "norma" and md["jerarquia_origen"] == "texto" and md["jerarquia"] != "resolucion"             and _RE_NOMBRE_RESOLUCION_ARCOTEL.search(nom_m):
        md["jerarquia"], md["jerarquia_origen"] = "resolucion", "nombre_archivo"
    md["jerarquia_corregida"] = md["jerarquia"]

    # --- emisor ---
    e = _primero(_EMI_RX, cab_m) or _primero(_EMI_RX, nom_sep)
    md["emisor"] = e[0] if e else "desconocido"
    # Tema por el título/encabezado (primeros 2500 caracteres) y el nombre: sirve para asignar dominio (telecom / competencia / general)
    tema_txt = _may(cab[:2500]) + nom_sep
    md["tema_competencia"] = bool(_TEMA_COMPETENCIA.search(tema_txt))
    md["tema_telecom"] = bool(_TEMA_TELECOM.search(tema_txt))
    a = _primero(_AUT_RX, cab_m[:900])
    md["autoridad_emisora"] = a[0] if a else ""
    md["menciona_norma_tecnica"] = "NORMA TECNICA" in cab_m[:1500] or "NORMA TECNICA" in nom_sep

    # --- número de la norma ---
    numero = ""
    for rx in _NUMEROS:
        m = rx.search(cab_m) or rx.search(nom_m)
        if m:
            numero = " ".join((m.group(1) if m.groups() and m.group(1) and rx is _NUMEROS[-1] else m.group(0)).split())
            break
    md["numero"] = numero
    anios_num = re.findall(r"(?<!\d)(19[89]\d|20[0-2]\d)(?!\d)", numero)
    md["anio_numero"] = int(anios_num[-1]) if anios_num else None

    # --- relación con otras normas (solo cabecera y nombre: la disposición derogatoria final es ruido) ---
    rel = next((v for v, rx in ((v, re.compile(r)) for v, r in _RELACIONES) if rx.search(cab_m[:1500]) or rx.search(nom_m)), "ninguna_detectada")
    md["relacion"] = rel

    # --- fechas ---
    lex = cabecera_lexis(paginas, max_fecha)
    ro = fecha_ro_membrete(paginas, max_fecha)
    md["fecha_ultima_modificacion"] = lex["ultima_modificacion"] if lex else None
    if lex:      # encabezado estructurado de Lexis: la fuente más fiable
        md["fecha_ro"], md["fecha_ro_confianza"], md["fecha_ro_origen"] = lex["fecha"], "alta", "lexis_encabezado"
        md["ro_edicion_tipo"], md["ro_edicion_numero"] = lex["tipo"], lex["numero"]
        md["fecha_ro_evidencia"] = f"Lexis: publicación {lex['fecha']} · {lex['tipo']} · N° {lex['numero']}"
    else:
        md["fecha_ro"] = ro[0]["fecha"] if ro else None
        md["fecha_ro_confianza"] = ro[0]["confianza"] if ro else ""   # media = cita de otra norma: NO se usa
        md["fecha_ro_origen"] = "membrete" if ro else ""
        md["ro_edicion_tipo"] = ro[0]["edicion_tipo"] if ro else None
        md["ro_edicion_numero"] = ro[0]["edicion_numero"] if ro else None
        md["fecha_ro_evidencia"] = ro[0]["evidencia"] if ro else ""

    exp = fechas_expedicion(paginas, max_fecha)
    md["fecha_expedicion"] = exp[0]["fecha"] if exp else None
    md["fecha_expedicion_origen"] = exp[0]["origen"] if exp else ""

    nom_f = buscar_fechas(nombre, max_fecha, es_nombre_archivo=True)
    md["fecha_nombre_archivo"] = nom_f[0]["fecha"] if nom_f else None
    solo_anio = re.findall(r"(?<!\d)(19[89]\d|20[0-2]\d)(?!\d)", nombre)
    md["anio_nombre_archivo"] = int(solo_anio[-1]) if solo_anio else None

    # --- fecha efectiva (ordena el documento en el tiempo) y su origen ---
    # RO en membrete > expedición explícita > fecha completa en el nombre. Una fecha de RO "media"
    # (mención aislada en el cuerpo) casi siempre es la cita de OTRA norma y nunca se usa.
    if md["fecha_ro"] and md["fecha_ro_confianza"] == "alta":
        efectiva, fuente = md["fecha_ro"], "ro_" + md["fecha_ro_origen"]
    elif md["fecha_expedicion"]:
        efectiva, fuente = md["fecha_expedicion"], "expedicion_" + md["fecha_expedicion_origen"]
    elif md["fecha_nombre_archivo"]:
        efectiva, fuente = md["fecha_nombre_archivo"], "nombre_archivo"
    else:
        efectiva, fuente = None, "sin_fecha"
    md["fecha_efectiva"] = efectiva
    md["fecha_efectiva_fuente"] = fuente
    # Evidencia de segundo nivel: solo el AÑO (del número de la norma o del nombre del archivo). Con
    # T1/T2 en límite de año alcanza para ubicar el documento en su periodo; se reporta aparte.
    # El año del NÚMERO solo vale para normas propias: en informes, borradores y comparativos el número del
    # nombre es el de OTRA norma ("...arcotel-2018-1012_version_1_2026" es de 2026, no de 2018).
    numero_es_propio = md["tipo_documento"] in ("norma", "titulo_habilitante")
    if efectiva:
        md["anio_efectivo"], md["anio_fuente"] = efectiva.year, "fecha_completa"
    elif md["anio_numero"] and numero_es_propio:
        md["anio_efectivo"], md["anio_fuente"] = md["anio_numero"], "numero_de_la_norma"
    elif md["anio_nombre_archivo"]:
        md["anio_efectivo"], md["anio_fuente"] = md["anio_nombre_archivo"], "nombre_archivo"
    else:
        md["anio_efectivo"], md["anio_fuente"] = None, "ninguna"

    # --- título de muestra, para auditar a mano ---
    lineas = [" ".join(l.split()) for l in cab.split("\n") if len(l.strip()) > 8][:3]
    md["cabecera_muestra"] = " | ".join(lineas)[:220]
    return md
