"""Invariantes automáticas sobre un árbol jerárquico, SIN referencia manual.

Cada detector marca una *anomalía*, no un error confirmado: son heurísticas que pueden tener falsos positivos
(p. ej. un artículo realmente derogado "(Derogado)" parece vacío; una numeración que de verdad salta). La precisión
de cada tipo se estima aparte, revisando una muestra a mano. Lo que sí miden es dónde difieren dos extractores sobre
los mismos documentos.

Taxonomía de errores de corte → tipos de anomalía que los aproximan:
  corte_espurio                 posible_corte_espurio, inicio_en_minuscula
  union_de_unidades             union_de_articulos
  perdida_de_orden              articulo_fuera_de_secuencia
  jerarquia_mal_asignada        salto_literal, literal_no_inicia_en_a, lista_reiniciada, salto_numeracion,
                                numeracion_reiniciada, numeracion_no_inicia_en_1, subenumeracion_absorbida,
                                posible_cierre_de_articulo
  contaminacion_encabezado_pie  encabezado_o_pie_en_texto
  articulo_faltante_o_duplicado articulo_faltante, articulo_duplicado, articulo_vacio
  texto_perdido_o_duplicado     linea_sin_nodo, offset_incoherente, solape_entre_nodos
  tabla                         (no se detecta automáticamente; solo revisión manual)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..segment.segmentador import RE_ENCABEZADO, RE_SEC_ANEXO, RE_SEC_CONSIDERANDO, RE_SEC_DISPOSITIVA
from .modelo import ArbolNorma, Nodo
from .parser import _RE_SOLO_MAYUS, RE_SEC_DISPOSICIONES

TAXONOMIA = {
    "corte_espurio": ("posible_corte_espurio", "inicio_en_minuscula"),
    "union_de_unidades": ("union_de_articulos",),
    "perdida_de_orden": ("articulo_fuera_de_secuencia",),
    "jerarquia_mal_asignada": ("salto_literal", "literal_no_inicia_en_a", "lista_reiniciada", "salto_numeracion",
                               "numeracion_reiniciada", "numeracion_no_inicia_en_1", "subenumeracion_absorbida",
                               "posible_cierre_de_articulo"),
    "contaminacion_encabezado_pie": ("encabezado_o_pie_en_texto",),
    "articulo_faltante_o_duplicado": ("articulo_faltante", "articulo_duplicado", "articulo_vacio"),
    "texto_perdido_o_duplicado": ("linea_sin_nodo", "offset_incoherente", "solape_entre_nodos"),
    "tabla": (),
}
TIPO_A_CATEGORIA = {t: c for c, ts in TAXONOMIA.items() for t in ts}
_BANDERAS_JERARQUIA = set(TAXONOMIA["jerarquia_mal_asignada"])

_RE_PIE = re.compile(r"^\s*(?:p[áa]g(?:ina|\.)?\s*\d+(?:\s*(?:de|/)\s*\d+)?|\d+\s*[-–]\s*suplemento|registro oficial\s+n[°ºo\.]*\s*\d+.*)\s*$", re.I)
_RE_ART_INCRUSTADO = re.compile(r"(?<=[\.;:]\s)Art(?:[íi]culo|\.)\s*\d+\s*[\.\-–—]+\s+\S")
_RE_NUM_ART = re.compile(r"^(\d+)")
_FIN_ORACION = (".", ";", ":", "!", "?", "”", '"', ")", "»")


@dataclass
class Anomalia:
    tipo: str
    doc_id: str
    nodo_id: str | None
    detalle: str
    linea: int | None = None

    @property
    def categoria(self) -> str:
        return TIPO_A_CATEGORIA.get(self.tipo, "otra")

    def a_dict(self) -> dict:
        return {"tipo": self.tipo, "categoria": self.categoria, "doc_id": self.doc_id, "nodo_id": self.nodo_id,
                "detalle": self.detalle, "linea": self.linea}


def _linea_de(texto: str, pos: int) -> int:
    return texto.count("\n", 0, pos) + 1


def _es_estructura(linea: str) -> bool:
    p = linea.strip()
    return bool(RE_ENCABEZADO.match(p) or RE_SEC_CONSIDERANDO.match(p) or RE_SEC_DISPOSITIVA.match(p) or RE_SEC_ANEXO.match(p)
                or RE_SEC_DISPOSICIONES.match(p))


def _integridad_offsets(arbol: ArbolNorma, texto: str, out: list[Anomalia]) -> None:
    tramos = []
    for n in arbol.recorrer():
        esperado = "\n".join(texto[a:b] for a, b in n.spans)
        if esperado != n.texto or any(not (0 <= a < b <= len(texto)) for a, b in n.spans):
            out.append(Anomalia("offset_incoherente", arbol.doc_id, n.id, "el texto del nodo no coincide con sus offsets"))
        tramos += [(a, b, n.id) for a, b in n.spans]
    tramos.sort()
    for (a1, b1, n1), (a2, b2, n2) in zip(tramos, tramos[1:]):
        if a2 < b1 and n1 != n2:
            out.append(Anomalia("solape_entre_nodos", arbol.doc_id, n2, f"se solapa con {n1}", _linea_de(texto, a2)))


def _cobertura(arbol: ArbolNorma, texto: str, out: list[Anomalia]) -> dict:
    """Líneas con contenido que ningún nodo cubre y que no son estructura (encabezado, RESUELVE, ANEXO…)."""
    cubiertas = sorted((a, b) for n in arbol.nodos.values() for a, b in (*n.spans, *n.estructura))
    pos, sin_nodo, total = 0, 0, 0
    lineas = texto.split("\n")
    tras_encabezado = False          # el parser consume como parte del encabezado su línea de nombre en mayúsculas
    for i, ln in enumerate(lineas, start=1):
        ini, fin = pos, pos + len(ln)
        pos = fin + 1
        if not ln.strip():
            continue
        total += 1
        nombre_de_encabezado = (tras_encabezado and len(ln.strip()) <= 120 and bool(_RE_SOLO_MAYUS.match(ln.strip()))
                                and not RE_ENCABEZADO.match(ln.strip()))
        tras_encabezado = bool(RE_ENCABEZADO.match(ln.strip()))
        if _es_estructura(ln) or nombre_de_encabezado:
            continue
        if not any(a < fin and b > ini for a, b in cubiertas):
            sin_nodo += 1
            out.append(Anomalia("linea_sin_nodo", arbol.doc_id, None, ln.strip()[:100], i))
    return {"lineas_con_contenido": total, "lineas_sin_nodo": sin_nodo}


def _secuencia_articulos(arbol: ArbolNorma, out: list[Anomalia]) -> None:
    previo = None
    for n in arbol.articulos():
        if n.tipo_unidad != "articulo" or n.seccion_acto == "anexo":
            previo = None if n.seccion_acto == "anexo" else previo
            continue
        if "id_duplicado" in n.banderas:
            out.append(Anomalia("articulo_duplicado", arbol.doc_id, n.id, f"etiqueta repetida: {n.etiqueta}"))
            continue
        m = _RE_NUM_ART.match(n.etiqueta or "")
        if not m:
            continue
        k = int(m.group(1))
        if previo is not None:
            if k > previo + 1:
                out.append(Anomalia("articulo_faltante", arbol.doc_id, n.id,
                                    f"salta de {previo} a {k}: faltan {list(range(previo + 1, k))[:8]}"))
            elif k < previo:
                out.append(Anomalia("articulo_fuera_de_secuencia", arbol.doc_id, n.id, f"{k} aparece después de {previo}"))
        previo = k      # se resincroniza tras cada ruptura: se cuentan eventos, no la cascada de los artículos siguientes


def _por_nodo(arbol: ArbolNorma, texto: str, out: list[Anomalia]) -> None:
    orden = list(arbol.recorrer())
    for idx, n in enumerate(orden):
        if n.nivel == "norma":
            continue
        for b in n.banderas:
            if b in _BANDERAS_JERARQUIA:
                out.append(Anomalia(b, arbol.doc_id, n.id, f"{n.ruta}", _linea_de(texto, n.char_start)))
        if n.nivel == "articulo" and not n.texto.strip() and not n.hijos:
            out.append(Anomalia("articulo_vacio", arbol.doc_id, n.id, n.ruta, _linea_de(texto, n.char_start)))
        for a, b in n.spans:
            for ln_off, ln in _lineas(texto, a, b):
                if _RE_PIE.match(ln) or RE_ENCABEZADO.match(ln.strip()):
                    out.append(Anomalia("encabezado_o_pie_en_texto", arbol.doc_id, n.id, ln.strip()[:100], _linea_de(texto, ln_off)))
            seg = texto[a:b]
            m = _RE_ART_INCRUSTADO.search(seg)
            if m:
                out.append(Anomalia("union_de_articulos", arbol.doc_id, n.id, seg[max(0, m.start() - 30):m.end() + 20],
                                    _linea_de(texto, a + m.start())))
        t = n.texto.strip()
        if t and t[0].islower() and n.nivel != "literal":
            out.append(Anomalia("inicio_en_minuscula", arbol.doc_id, n.id, t[:60], _linea_de(texto, n.char_start)))
        if t and not t.endswith(_FIN_ORACION) and not n.hijos and idx + 1 < len(orden):
            sig = orden[idx + 1].texto.strip()
            if sig and sig[0].islower():
                out.append(Anomalia("posible_corte_espurio", arbol.doc_id, n.id, f"…{t[-40:]} | {sig[:30]}…",
                                    _linea_de(texto, n.spans[-1][1] if n.spans else n.char_start)))


def _lineas(texto: str, a: int, b: int):
    pos = a
    for ln in texto[a:b].split("\n"):
        yield pos, ln
        pos += len(ln) + 1


def verificar(arbol: ArbolNorma, texto: str) -> tuple[list[Anomalia], dict]:
    """(anomalías, resumen). No modifica el árbol."""
    out: list[Anomalia] = []
    _integridad_offsets(arbol, texto, out)
    cob = _cobertura(arbol, texto, out)
    _secuencia_articulos(arbol, out)
    _por_nodo(arbol, texto, out)
    niveles = {nv: sum(1 for n in arbol.nodos.values() if n.nivel == nv) for nv in ("articulo", "numeral", "subnumeral", "literal")}
    por_cat: dict[str, int] = {}
    for an in out:
        por_cat[an.categoria] = por_cat.get(an.categoria, 0) + 1
    resumen = {"doc_id": arbol.doc_id, "n_caracteres": arbol.n_caracteres, **niveles, **cob,
               "n_anomalias": len(out), "por_categoria": por_cat}
    return out, resumen
