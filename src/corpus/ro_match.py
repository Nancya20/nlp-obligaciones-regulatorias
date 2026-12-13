"""Cruce de los documentos del corpus con el manifiesto de normas del Índice Mensual del Registro Oficial.

La fecha de publicación oficial (y el número de edición) del Índice es la fecha canónica de los splits. El cruce es por el número de
la norma (ARCOTEL-2025-0277, 05-04-ARCOTEL-2017, 0858-ARCOTEL-2017, MINTEL-MINTEL-2019-0012, SCPM-DS-2019-012…), normalizado a una clave
(emisor, año, secuencia) que no depende de cómo se escriba.
"""
from __future__ import annotations

import re
import unicodedata


def _may(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", str(t)) if unicodedata.category(c) != "Mn").upper()


_SEP = r"[-\s_./]*"


def claves(texto: str) -> set[tuple]:
    """Claves de número de norma que aparecen en un texto (nombre de archivo, número, título del índice)."""
    t = _may(texto)
    k: set[tuple] = set()
    for m in re.finditer(r"ARCOTEL" + _SEP + r"(?:[A-Z]{2,6}" + _SEP + r")?(\d{4})" + _SEP + r"(\d{2,6})(?!\d)", t):        # ARCOTEL-2025-0277, ARCOTEL-CJDA-2020-0051, ARCOTEL-2015-000061
        k.add(("ARCOTEL", int(m.group(1)), int(m.group(2))))
    # el tipo de sesión del Directorio se escribe SO, SE, SRO, SR… según la fuente («01-06SRO-ARCOTEL-2024» en el Índice, «No. 01-06SO-ARCOTEL-2024» en la carátula)
    for m in re.finditer(r"(?<!\d)(\d{1,4})" + _SEP + r"(?:(\d{1,4})" + _SEP + r")?(?:S[A-Z]{1,3})?" + _SEP + r"ARCOTEL" + _SEP + r"(\d{4})(?!\d)", t):
        a, b, y = m.group(1), m.group(2), int(m.group(3))
        k.add(("ARCOTEL", y, int(a)) if b is None else ("ARCOTEL-DIR", y, int(a), int(b)))            # 0858-ARCOTEL-2017 / 05-04-ARCOTEL-2017 (Directorio)
    # MINTEL-MINTEL-2026-0003, MINTELMINTEL-2025-0022, MINTEL-STAP-2026-0001-R, MINTEL-CGJ-2025-0009-R, MINTELSTAP-2025-0002-R (la unidad emisora va pegada o separada).
    # La numeración se reinicia por unidad (MINTEL-MINTEL-2026-0001 ≠ MINTEL-CGJ-2026-0001-R ≠ MINTEL-STAP-2026-0001-R): la clave lleva la unidad.
    for m in re.finditer(r"MINTEL" + _SEP + r"(?:([A-Z]{2,12})" + _SEP + r")?(\d{4})" + _SEP + r"(\d{2,6})(?!\d)", t):
        unidad = m.group(1) or ""
        sufijo = "-CGJ" if "CGJ" in unidad else "-STAP" if "STAP" in unidad else ""
        k.add(("MINTEL" + sufijo, int(m.group(2)), int(m.group(3))))
    for m in re.finditer(r"SCPM" + _SEP + r"(?:[A-Z]{2,6}" + _SEP + r")?(\d{4})" + _SEP + r"(\d{2,4})(?!\d)", t):
        k.add(("SCE", int(m.group(1)), int(m.group(2))))
    return k


# A veces el campo «numero_norma» del Índice queda vacío o truncado («ARCOTEL», «2232» = una resolución de la CAN citada en el título) pero el título EMPIEZA
# con el código de la propia norma: «ARCOTEL-2023-0212 Expídese el procedimiento…». Solo se acepta el código al INICIO (los títulos citan otras normas más adelante).
_CODIGO_INICIAL = re.compile(r"^\s*((?:\d{1,4}[-\s])?\d{1,4}(?:[-\s]?S[A-Z]{1,3})?[-\s]ARCOTEL[-\s]\d{4}|ARCOTEL[-\s](?:[A-Z]{2,6}[-\s])?\d{4}[-\s]\d{2,6}|"
                             r"MINTEL[-\s]?(?:[A-Z]{2,12}[-\s]?)?\d{4}[-\s]\d{2,6}(?:-[A-Z]{1,3})?)(?!\d)", re.I)


def numero_propio(n: dict) -> str:
    """Número de la propia norma: `numero_norma` si trae una clave reconocible; si no, el código con que EMPIEZA el título («ARCOTEL-2023-0212 Expídese…») o el
    de la cola «… Res. Nº ARCOTEL 2020-244. R.O …» con que el Índice cierra cada título (la última «Res.»)."""
    num = n.get("numero_norma", "") or ""
    if claves(num):
        return num
    t = n.get("titulo", "") or ""
    m = _CODIGO_INICIAL.match(t)
    if not m:
        colas = list(re.finditer(r"(?:Res|Acdo)\.", t, re.I))          # el Índice cierra cada título con «Res. <número>» o «Acdo. <número>» (MINTEL)
        if colas:
            m = _CODIGO_INICIAL.match(t[colas[-1].end():].lstrip(" Nºº°o.roNR"))
    return re.sub(r"\s+", "-", m.group(1).strip()) if m else num


# Normas de organización de la propia entidad (no regulan a los prestadores): por el título del Índice. Un título que REFORMA o DEROGA una norma citada («Se reforma el Acuerdo
# No. MINTELMINTEL-2024-0032») hereda la naturaleza de la norma citada, porque su propio título no la dice.
_INTERNO_TITULO = re.compile(r"reglamento interno|c[oó]digo de [eé]tica|comit[eé] de [eé]tica|talento humano|fondos? rotativos?|trabajadores amparados|"
                             r"servidores (?:p[uú]blicos )?(?:del|de la)|estatuto org[aá]nico|gesti[oó]n por procesos", re.I)


def es_interna_por_indice(n: dict, por_clave: dict[tuple, dict]) -> bool:
    titulo = n.get("titulo", "") or ""
    if _INTERNO_TITULO.search(titulo):
        return True
    propio = claves(numero_propio(n))
    return any(_INTERNO_TITULO.search((por_clave[c].get("titulo") or "")) for c in claves(titulo) - propio if c in por_clave)


def indexar_normas(normas: list[dict]) -> dict[tuple, dict]:
    """clave -> entrada del índice (la de fecha más antigua si una norma aparece varias veces: rectificaciones, reformas)."""
    idx: dict[tuple, dict] = {}
    for n in normas:
        for c in claves(numero_propio(n)):      # SOLO el número propio: los títulos citan otras normas («Se reforma la Resolución 04-03-…»)
            if c not in idx or n["fecha_publicacion"] < idx[c]["fecha_publicacion"]:
                idx[c] = n
    return idx


def emparejar(docs, normas: list[dict]) -> dict:
    """{índice de fila del DataFrame de documentos: entrada del RO}. Un documento se empareja si comparte alguna clave de número."""
    idx = indexar_normas(normas)
    out = {}
    for i, r in docs.iterrows():
        cs = claves(" ".join(str(r.get(c, "")) for c in ("nombre", "numero", "man_numero") if r.get(c) is not None))
        hits = [idx[c] for c in cs if c in idx]
        if hits:
            out[i] = min(hits, key=lambda n: n["fecha_publicacion"])
    return out


def entradas_con_documento(docs, normas: list[dict]) -> set[int]:
    """Posiciones de `normas` cuyo número coincide con el de algún documento del corpus (para medir cobertura del universo publicado)."""
    claves_docs: set[tuple] = set()
    for _, r in docs.iterrows():
        claves_docs |= claves(" ".join(str(r.get(c, "")) for c in ("nombre", "numero", "man_numero") if r.get(c) is not None))
    return {i for i, n in enumerate(normas) if claves(numero_propio(n)) & claves_docs}
