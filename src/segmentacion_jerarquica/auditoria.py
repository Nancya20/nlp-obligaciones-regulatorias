"""Auditoría de la integridad del texto (pérdida de palabras) entre el PDF y los nodos del parser, y de la numeración decimal.

Etapas del flujo y qué se compara en cada una:
  1. PDF -> extracción bruta (`src/corpus/extraccion.py`, `get_text("text")` de PyMuPDF): se compara el multiconjunto de palabras de cada página
     contra `get_text("words")` del mismo PDF (`palabras_pdf_vs_bruta`).
  2. extracción bruta -> texto limpio (`src/corpus/limpieza.py`, `construir_texto_limpio`): aquí se pierden palabras cuando `detectar_boilerplate`
     declara «membrete» una línea corta que se repite en >= 40 % de las páginas. En un PDF justificado donde cada palabra de ciertas frases
     queda en su propia línea («La / Agencia / de / Regulación …»), esas palabras sueltas se eliminan en todo el documento.
  3. texto limpio -> nodos del parser: los nodos son rebanadas por offsets del texto limpio; no pierden palabras (se verifica).

Método de la etapa 2, exacto y sin alineaciones aproximadas: se separan las claves de membrete en MEMBRETES REALES (>= 80 % de sus apariciones en las
tres primeras o tres últimas líneas de la página) y PALABRAS DE CUERPO (el resto). Las líneas de palabras de cuerpo se marcan con un carácter
invisible (U+2063 tras la primera letra de cada palabra), se vuelve a limpiar conservándolas (solo se eliminan los membretes reales) y se construye el
árbol con el mismo parser. Un nodo «pierde palabras» si su texto en el árbol de referencia tiene palabras marcadas que el árbol actual no tiene.
No modifica ningún archivo del pipeline: el texto de referencia se calcula en memoria.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from unittest import mock

from ..corpus import limpieza
from ..corpus.limpieza import (ESTRUCTURA, _CABECERA_RO, _FIRMA, _PAGINA, _clave_linea, construir_texto_limpio, detectar_boilerplate,
                               normalizar_pagina)
from .modelo import ArbolNorma
from .parser import construir_arbol

MARCA = "⁣"
_PALABRA = re.compile(r"\S+")
_FIN_ORACION = re.compile(r"[\.\:\;\?\!]\s*[\"”’)\]]*$")


# ---------------------------------------------------------------- etapa 1
def palabras_pdf_vs_bruta(ruta_pdf, paginas_brutas: list[str]) -> dict:
    """Páginas cuyo multiconjunto de palabras difiere entre `get_text("words")` y la extracción bruta (debe ser 0)."""
    import fitz
    tok = lambda s: Counter(re.findall(r"\w+", s.lower()))
    difieren, total_pdf, total_bruta = 0, 0, 0
    with fitz.open(ruta_pdf) as doc:
        for i, pg in enumerate(doc):
            w = tok(" ".join(x[4] for x in pg.get_text("words")))
            t = tok(paginas_brutas[i]) if i < len(paginas_brutas) else Counter()
            total_pdf += sum(w.values())
            total_bruta += sum(t.values())
            difieren += w != t
    return {"paginas": len(paginas_brutas), "paginas_que_difieren": difieren, "palabras_pdf": total_pdf, "palabras_bruta": total_bruta}


# ---------------------------------------------------------------- etapa 2
def _lineas_utiles(pagina: str) -> list[str]:
    return [s for s in (" ".join(l.split()) for l in pagina.split("\n")) if s]


def clasificar_claves(paginas_norm: list[str], umbral_borde: float = 0.8) -> dict:
    """Claves que `detectar_boilerplate` elimina hoy, separadas en membretes reales y palabras de cuerpo."""
    boiler = detectar_boilerplate(paginas_norm)
    borde: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for p in paginas_norm:
        ls = _lineas_utiles(p)
        for i, s in enumerate(ls):
            k = _clave_linea(s)
            if k in boiler:
                borde[k][1] += 1
                borde[k][0] += i < 3 or i >= len(ls) - 3
    membretes = {k for k, (b, t) in borde.items() if t and b / t >= umbral_borde}
    return {"boiler": boiler, "membretes": membretes, "cuerpo": boiler - membretes,
            "detalle": {k: (b, t) for k, (b, t) in borde.items()}}


def _marcar(linea: str) -> str:
    return " ".join(w[:1] + MARCA + w[1:] for w in linea.split())


def texto_referencia_marcado(paginas_brutas: list[str]) -> tuple[str, dict]:
    """Texto limpio que CONSERVA las palabras de cuerpo que hoy se eliminan (marcadas con U+2063) y elimina solo los membretes reales."""
    norm = [normalizar_pagina(p) for p in paginas_brutas]
    cls = clasificar_claves(norm)
    marcadas = []
    for p in norm:
        nuevas = []
        for l in p.split("\n"):
            s = " ".join(l.split())
            # Las líneas que la limpieza ya elimina por otra regla (número de página, firma, cabecera del Registro Oficial) no son palabras de cuerpo
            # perdidas por la regla de membretes: no se marcan, para que sigan eliminándose igual en la referencia.
            propia = bool(s) and (_PAGINA.match(s) or _FIRMA.match(s) or _CABECERA_RO.match(s))
            nuevas.append(_marcar(s) if s and not propia and _clave_linea(s) in cls["cuerpo"] and not ESTRUCTURA.match(s) else l)
        marcadas.append("\n".join(nuevas))
    with mock.patch.object(limpieza, "detectar_boilerplate", lambda paginas, *a, **k: set(cls["membretes"])):
        texto, _ = construir_texto_limpio(marcadas)
    return texto, cls


def texto_actual(paginas_brutas: list[str]) -> str:
    return construir_texto_limpio(paginas_brutas)[0]


def palabras(texto: str) -> list[str]:
    return [m.group(0) for m in _PALABRA.finditer(texto)]


def consistente(texto_ref: str, texto_cur: str) -> bool:
    """Quitando las palabras marcadas, el texto de referencia tiene exactamente las palabras del actual (en el mismo orden)."""
    return [w for w in palabras(texto_ref) if MARCA not in w] == palabras(texto_cur)


def eventos_de_perdida(texto_ref: str, texto_cur: str) -> list[dict]:
    """Corridas de palabras marcadas: `palabras`, `inicio_oracion` (siguen a un punto o a una etiqueta, no a texto corrido), `continua` (hay
    texto después) y `offset_cur` (comienzo de la siguiente palabra conservada en el texto actual)."""
    ref = list(_PALABRA.finditer(texto_ref))
    kept = [m for m in _PALABRA.finditer(texto_cur)]
    eventos, k, i = [], 0, 0
    while i < len(ref):
        if MARCA in ref[i].group(0):
            j = i
            while j < len(ref) and MARCA in ref[j].group(0):
                j += 1
            previa = ref[i - 1].group(0) if i else ""
            inicio = (not previa) or bool(_FIN_ORACION.search(previa)) or texto_ref[ref[i - 1].end():ref[i].start()].count("\n") > 0
            eventos.append({"palabras": [w.replace(MARCA, "") for w in (m.group(0) for m in ref[i:j])], "inicio_oracion": inicio,
                            "continua": j < len(ref), "offset_cur": kept[k].start() if k < len(kept) else len(texto_cur)})
            i = j
        else:
            k += 1
            i += 1
    return eventos


def _palabras_perdidas_por_nodo(arbol_ref: ArbolNorma) -> dict[str, list[str]]:
    return {n.id: [w.replace(MARCA, "") for w in palabras(n.texto) if MARCA in w] for n in arbol_ref.nodos.values()}


def text_integrity(arbol_cur: ArbolNorma, arbol_ref: ArbolNorma, ids: list[str] | None = None) -> dict:
    """text_integrity = proporción de nodos cuyo texto conserva todas las palabras del PDF (descontados los membretes reales y los números de página).

    Se evalúan los nodos que existen en ambos árboles (mismo id). Un nodo sin texto propio no cuenta. Devuelve la proporción y el detalle."""
    perdidas = _palabras_perdidas_por_nodo(arbol_ref)
    base = [i for i in (ids if ids is not None else list(arbol_cur.nodos)) if i in arbol_ref.nodos and i in arbol_cur.nodos
            and i != arbol_cur.raiz_id and arbol_ref.nodos[i].texto.strip()]
    con_perdida = [i for i in base if perdidas[i]]
    return {"n_nodos": len(base), "n_con_perdida": len(con_perdida),
            "text_integrity": (1 - len(con_perdida) / len(base)) if base else None,
            "palabras_perdidas": sum(len(perdidas[i]) for i in base),
            "ids_con_perdida": con_perdida, "detalle": {i: " ".join(perdidas[i]) for i in con_perdida},
            "sin_contraparte": sorted(set(ids or []) - set(arbol_cur.nodos) - set(arbol_ref.nodos))}


def auditar_texto(doc_id: str, paginas_brutas: list[str]) -> dict:
    """Todo lo necesario para un documento: textos, árboles, eventos y consistencia. No lee archivos."""
    ref, cls = texto_referencia_marcado(paginas_brutas)
    cur = texto_actual(paginas_brutas)
    return {"texto_ref": ref, "texto_cur": cur, "clasificacion": cls, "consistente": consistente(ref, cur),
            "arbol_ref": construir_arbol(ref, doc_id), "arbol_cur": construir_arbol(cur, doc_id),
            "eventos": eventos_de_perdida(ref, cur)}


# ---------------------------------------------------------------- numeración decimal
def subnumerales(arbol: ArbolNorma) -> list:
    return [n for n in arbol.recorrer() if n.nivel == "subnumeral"]


def rangos_de_linea_subnumeral(arbol: ArbolNorma, texto: str) -> list[tuple[int, int]]:
    """(inicio, fin) de la línea de cada subnumeral (etiqueta incluida) sobre el texto limpio."""
    out = []
    for n in subnumerales(arbol):
        a = n.spans[0][0] if n.spans else n.char_fin
        ini = texto.rfind("\n", 0, a) + 1
        fin = texto.find("\n", a)
        out.append((ini, len(texto) if fin < 0 else fin))
    return out
