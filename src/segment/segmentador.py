"""Segmentación de un documento en fragmentos con offsets de caracteres.

Reglas (documentadas en docs/segmentacion.md):
  1. Unidad = oración, o numeral/literal completo, que puede contener una proposición normativa.
  2. Los encabezados (TÍTULO/CAPÍTULO/SECCIÓN) no son fragmentos; solo actualizan el contexto.
  3. La etiqueta estructural ("Art. 5.-", "3.", "a)") y el título del artículo ("Objeto.-") quedan
     FUERA del texto del fragmento; char_start apunta al primer carácter del contenido.
  4. Los literales/numerales que continúan una oración introductoria terminada en ":" guardan
     lead_in_id (la oración introductoria se conserva como fragmento propio).
  5. Los fragmentos por encima de (max_tokens - margen) se dividen en ';' o ',' cerca del punto
     medio (fragmentado=True) para respetar el límite de los encoders.
"""
from __future__ import annotations

import re
import unicodedata

ABREVIATURAS = {
    "art", "arts", "no", "nro", "num", "núm", "lit", "inc", "sr", "sra", "srta", "dr", "dra",
    "ing", "lcdo", "lcda", "abg", "msc", "mgs", "ec", "cía", "cia", "etc", "pág", "pp", "cap", "sec",
    "ej", "vs", "av", "dm", "sa", "cel", "tlf", "reg", "res", "dic", "ene", "feb", "abr", "jun",
    "jul", "ago", "sep", "sept", "oct", "nov", "ss", "sgtes", "ibíd", "cf",
}
RE_ARTICULO = re.compile(r"^Art(?:[íi]culo|\.)\s*(\d+[A-Za-z0-9\.\-]*?)\s*[\.\-–—]*\s+(.*)$", re.S)
RE_TITULO_ART = re.compile(r"^([A-ZÁÉÍÓÚÑ¿][^\.]{2,90}?)\.\s*[-–—]\s+(?=\S)")
RE_ENCABEZADO = re.compile(
    r"^(?:T[ÍI]TULO|CAP[ÍI]TULO|SECCI[ÓO]N|LIBRO|PAR[ÁA]GRAFO)\b"
    r"|^(?:T[íi]tulo|Cap[íi]tulo|Secci[óo]n|Libro)\s+(?:[IVXLC]+|\d+|[ÚU]nic[oa]|Primer[oa]|Segund[oa]|Tercer[oa])\b")
RE_DISPOSICION = re.compile(   # la puntuación tras la etiqueta es obligatoria: "Disposición Transitoria Segunda," no es etiqueta
    r"^(?:(?i:DISPOSICI[ÓO]N(?:ES)?)\s+\w+(?:\s+\w+)?\s*[\.\-–—:]+|(?i:PRIMERA|SEGUNDA|TERCERA|CUARTA|QUINTA|SEXTA|"
    r"S[ÉE]PTIMA|OCTAVA|NOVENA|D[ÉE]CIMA\w*|[ÚU]NICA)\s*[\.\-–—:]+)\s*")
# Secciones de un acto: considerandos (exposición de motivos) | dispositivo (lo que ordena) | anexo
RE_SEC_CONSIDERANDO = re.compile(r"^(?:CONSIDERANDO|VISTOS?|ANTECEDENTES)\s*[:\.\-–—]*$", re.I)
RE_SEC_DISPOSITIVA = re.compile(r"^(?:RESUELVEN?|EXPIDEN?|ACUERDAN?|DECRETAN?)\b")
RE_SEC_ANEXO = re.compile(r"^ANEXOS?\b")
RE_QUE = re.compile(r"^Que\s*,")
RE_NUMERAL = re.compile(r"^(\d{1,3})[\.\)]\s+")
RE_LITERAL = re.compile(r"^([a-zñ]{1,2})\)\s+")
RE_VINETA = re.compile(r"^[-•●▪–]\s+")
RE_ROTULO_SOLO = re.compile(r"^Art(?:[íi]culo|\.)\s*(\d+[A-Za-z0-9\.\-]*?)\s*[\.\-–—]*\s*$")
RE_FRONTERA = re.compile(r"([\.\?\!])([\"”’)\]]*)\s+(?=[A-ZÁÉÍÓÚÑ¿¡\d\"“(])")
RE_ULTIMA_PALABRA = re.compile(r"([\wÁÉÍÓÚÑáéíóúñ\.]+)$")


def _es_abreviatura(previo: str) -> bool:
    m = RE_ULTIMA_PALABRA.search(previo[-40:])
    if not m:
        return False
    w = m.group(1).lower().rstrip(".")
    if w.replace(".", "") in ABREVIATURAS or w in ABREVIATURAS:
        return True
    return len(w.replace(".", "")) == 1 or bool(re.fullmatch(r"(?:[a-z]\.){2,}", m.group(1).lower()))


def dividir_oraciones(texto: str) -> list[tuple[int, int]]:
    """Posiciones (ini, fin) de cada oración dentro de `texto`."""
    cortes, ini = [], 0
    for m in RE_FRONTERA.finditer(texto):
        fin = m.start() + len(m.group(1)) + len(m.group(2))
        if _es_abreviatura(texto[ini:m.start()] + m.group(1)) and m.group(1) == ".":
            continue
        cortes.append((ini, fin))
        ini = m.end()
    cortes.append((ini, len(texto)))
    return [(a, b) for a, b in cortes if texto[a:b].strip()]


def dividir_largo(texto: str, offset: int, limite_tokens: int, contar) -> list[tuple[int, int]]:
    """Divide (recursivo) un texto que excede el límite; devuelve (ini, fin) absolutos."""
    if contar(texto) <= limite_tokens or len(texto) < 60:
        return [(offset, offset + len(texto))]
    mitad = len(texto) // 2
    candidatos = [m.end() for m in re.finditer(r";\s+|,\s+(?=(?:y|o|e|u|así|además|sin)\b)|,\s+", texto)]
    buenos = [c for c in candidatos if 20 < c < len(texto) - 20]
    if buenos:
        corte = min(buenos, key=lambda c: abs(c - mitad))
    else:
        espacios = [m.end() for m in re.finditer(r"\s+", texto) if 20 < m.end() < len(texto) - 20]
        if not espacios:
            return [(offset, offset + len(texto))]
        corte = min(espacios, key=lambda c: abs(c - mitad))
    izq, der = texto[:corte].rstrip(), texto[corte:]
    ajuste = len(texto[corte:]) - len(texto[corte:].lstrip())
    return (dividir_largo(izq, offset, limite_tokens, contar) +
            dividir_largo(der.lstrip(), offset + corte + ajuste, limite_tokens, contar))


def _quitar_etiqueta(par: str):
    """Devuelve (nivel, articulo|None, desplazamiento, texto_contenido)."""
    m = RE_ARTICULO.match(par)
    if m:
        cuerpo, desp = m.group(2), m.start(2)
        t = RE_TITULO_ART.match(cuerpo)
        if t:
            desp += t.end()
            cuerpo = cuerpo[t.end():]
        return "articulo", m.group(1).rstrip(".-"), desp, cuerpo
    m = RE_DISPOSICION.match(par)
    if m and m.end() < len(par):
        return "disposicion", None, m.end(), par[m.end():]
    for nivel, rx in (("numeral", RE_NUMERAL), ("literal", RE_LITERAL), ("vineta", RE_VINETA)):
        m = rx.match(par)
        if m:
            return nivel, None, m.end(), par[m.end():]
    return "parrafo", None, 0, par


def _indice_formula(texto: str):
    """Línea de la primera fórmula resolutiva (RESUELVE, EXPIDE, ACUERDA, DECRETA), solo si antes hay considerandos reconocibles:
    lo anterior es contexto y no lleva `articulo` (las citas de otras normas no son artículos de este documento)."""
    hay = False
    for i, ln in enumerate(texto.split("\n")):
        p = ln.strip()
        if RE_SEC_DISPOSITIVA.match(p):
            return i if hay else None
        if RE_SEC_CONSIDERANDO.match(p) or RE_QUE.match(p):
            hay = True
    return None


def segmentar(texto: str, mapa_paginas: list[dict], contar_tokens, max_tokens: int, margen: int) -> list[dict]:
    limite = max_tokens - margen
    frags: list[dict] = []
    articulo, lead_in_id, capitulo = None, None, None
    seccion, considerandos_explicitos, vio_articulo = "dispositivo", False, False
    pos = 0
    formula = _indice_formula(texto)
    from .frontera import frontera_resolutiva          # import diferido: frontera.py importa las expresiones de este módulo
    linea_frontera = frontera_resolutiva(texto)[0]     # primera línea de la parte dispositiva, si se puede decidir (docs/decisiones/fiabilidad_metadato_seccion.md)
    cerrado = False
    for idx_p, par in enumerate(texto.split("\n")):
        ini_par = pos
        pos += len(par) + 1
        if not par.strip():
            continue
        pagina = mapa_paginas[idx_p]["pagina"] if idx_p < len(mapa_paginas) else None
        p = par.strip()
        if linea_frontera is not None and not cerrado:
            if idx_p < linea_frontera:
                seccion = "considerandos"               # todo lo anterior a la fórmula resolutiva es preámbulo
            else:
                seccion, cerrado = "dispositivo", True  # desde la frontera es parte dispositiva; los considerandos no se reabren
        if RE_SEC_CONSIDERANDO.match(p):
            if not cerrado:
                seccion, considerandos_explicitos = "considerandos", True
            continue
        if RE_SEC_DISPOSITIVA.match(p):
            seccion = "dispositivo"
            articulo = None
            if len(p.split()) <= 2:          # "RESUELVE:" solo; si trae más texto ("EXPIDE la siguiente…") se procesa
                continue
        elif RE_SEC_ANEXO.match(p):
            seccion = "anexo"
        elif seccion == "dispositivo" and not vio_articulo and not cerrado and RE_QUE.match(p):
            seccion = "considerandos"       # considerandos sin encabezado (p. ej. códigos Lexis antes del Art. 1)
        if RE_ENCABEZADO.match(par):
            capitulo = par[:120]
            lead_in_id = None
            continue
        m_solo = RE_ROTULO_SOLO.match(par)
        if m_solo and seccion != "considerandos":
            articulo, lead_in_id = m_solo.group(1).rstrip(".-"), None
        nivel, art, desp, contenido = _quitar_etiqueta(par)
        en_preambulo = formula is not None and idx_p < formula
        if nivel == "articulo":
            articulo, lead_in_id = (None if en_preambulo else art), None
            if seccion == "considerandos" and not considerandos_explicitos:
                seccion = "dispositivo"     # el primer artículo cierra unos considerandos que no tenían encabezado
            if seccion == "dispositivo":
                vio_articulo = True
        elif nivel in ("parrafo", "disposicion"):
            lead_in_id = None if nivel == "disposicion" else lead_in_id
        base = ini_par + desp
        for a, b in dividir_oraciones(contenido):
            s = contenido[a:b]
            lstrip = len(s) - len(s.lstrip())
            s = s.strip()
            if not s:
                continue
            ini = base + a + lstrip
            for (fa, fb) in dividir_largo(s, ini, limite, contar_tokens):
                trozo = texto[fa:fb]
                frags.append({
                    "char_start": fa, "char_end": fb, "texto": trozo, "articulo": None if en_preambulo else articulo,
                    "capitulo": capitulo, "seccion": seccion, "nivel": nivel if nivel != "parrafo" else "oracion",
                    "pagina": pagina, "fragmentado": (fa, fb) != (ini, ini + len(s)),
                    "lead_in_ord": lead_in_id if nivel in ("numeral", "literal", "vineta") else None,
                    "termina_en_dos_puntos": trozo.rstrip().endswith(":"),
                })
                if trozo.rstrip().endswith(":"):
                    lead_in_id = len(frags) - 1
    return frags


# ---------------- filtro de candidatos -----------------
_INDICE = re.compile(r"\.{5,}\s*\d+\s*$|\s\d+\s*$(?<=\.{3}\s\d)")


def es_candidato(texto: str, min_chars: int, min_palabras: int) -> tuple[bool, str]:
    t = texto.strip()
    palabras = t.split()
    if len(t) < min_chars:
        return False, "corto"
    if len(palabras) < min_palabras:
        return False, "pocas_palabras"
    letras = [c for c in t if c.isalpha()]
    if not letras or len(letras) / max(1, len(t.replace(" ", ""))) < 0.6:
        return False, "poco_alfabetico"
    if re.search(r"\.{5,}", t):
        return False, "indice_o_puntos_guia"
    if sum(c.isupper() for c in letras) / len(letras) > 0.85 and len(palabras) <= 20:
        return False, "encabezado_mayusculas"
    if re.match(r"^(?:Firmado|Documento firmado|Registro Oficial\b.{0,20}$|P[áa]gina \d)", t, re.I):
        return False, "mobiliario_pagina"
    return True, ""


def sin_tildes(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
