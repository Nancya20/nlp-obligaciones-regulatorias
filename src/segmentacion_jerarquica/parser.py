"""Construye el árbol norma > artículo > numeral > literal desde el texto limpio de un documento.

Entrada: el texto de `data/interim/textos/<doc_id>.txt` (un párrafo por línea). Reutiliza las expresiones de
etiquetas de `src/segment/segmentador.py` (solo importadas, ese módulo no se toca) para que ambos segmentadores
coincidan en qué es una etiqueta.

Reglas de asignación (todas dejan una `bandera` en el nodo cuando hay duda, para que se pueda auditar):
  - Un artículo (o disposición transitoria/general/final/derogatoria) cuelga de la norma.
  - Un numeral "n." cuelga del artículo. Si n sigue al anterior es hermano; "1." tras un literal se absorbe como
    texto del literal (no hay un quinto nivel); "1." tras numerales previos abre una lista nueva (bandera).
  - Un literal "x)" cuelga del numeral abierto, o del artículo si no hay numeral. Si sigue al anterior es hermano;
    "a)" abre una lista nueva; cualquier otra letra se acepta con la bandera `salto_literal`.
  - Un encabezado (LIBRO/TÍTULO/CAPÍTULO/SECCIÓN) no es nodo: actualiza `contexto` y cierra el artículo abierto.
  - Párrafo sin etiqueta y viñeta: se agregan al nodo abierto más profundo. Si ese nodo es un numeral/literal cuyo
    texto previo termina en punto y el párrafo empieza en mayúscula, queda la bandera `posible_cierre_de_articulo`:
    sin sangría no se puede saber si continúa el literal o cierra el artículo (es la ambigüedad principal).
No infiere vigencia: los campos quedan vacíos (ver `modelo.py`).
"""
from __future__ import annotations

import re

from ..segment.segmentador import (RE_ARTICULO, RE_ENCABEZADO, RE_LITERAL, RE_NUMERAL, RE_SEC_ANEXO,
                                   RE_SEC_CONSIDERANDO, RE_SEC_DISPOSITIVA, RE_QUE, RE_TITULO_ART, RE_DISPOSICION,
                                   _quitar_etiqueta)
from .citas import es_cita_de_articulo
from .modelo import ArbolNorma, Nodo

ALFABETO = "abcdefghijklmnñopqrstuvwxyz"
# Rótulo de artículo en una línea propia («Artículo 1.-»): en algunos PDF el rótulo, el título y el cuerpo van en líneas separadas y la
# limpieza deja el rótulo como un párrafo suelto. Se reconoce como artículo; el título puede venir en la línea siguiente.
# Subnumeral decimal: «2.1.», «2.2 », «2.10.», «2.1.1.»; la etiqueta se guarda como TEXTO ("2.10" no es "2.1").
RE_SUBNUMERAL = re.compile(r"^(\d{1,3}(?:\.\d{1,3})+)[\.\)]?\s+(?=\S)")
# Encabezado de la sección de disposiciones («DISPOSICIONES GENERALES», «DISPOSICIÓN DEROGATORIA»): registra la sección como contexto y no es texto del nodo anterior.
RE_SEC_DISPOSICIONES = re.compile(r"^DISPOSICI[ÓO]N(?:ES)?\s+(GENERAL(?:ES)?|TRANSITORIAS?|FINAL(?:ES)?|DEROGATORIAS?|REFORMATORIAS?|ESPECIAL(?:ES)?)\s*[:\.]?\s*$")
_RE_SECCION_EN_ROTULO = re.compile(r"\b(GENERAL(?:ES)?|TRANSITORIAS?|FINAL(?:ES)?|DEROGATORIAS?|REFORMATORIAS?|ESPECIAL(?:ES)?)\b", re.I)
_SECCION_DISPOSICION = {"GENERAL": "General", "TRANSITORIA": "Transitoria", "FINAL": "Final", "DEROGATORIA": "Derogatoria",
                        "REFORMATORIA": "Reformatoria", "ESPECIAL": "Especial"}


def _seccion_de_disposicion(palabra: str) -> str:
    p = palabra.upper()
    return _SECCION_DISPOSICION[p[:-2] if p.endswith("ES") and p[:-2] in _SECCION_DISPOSICION else p.rstrip("S")]


RE_ROTULO_SOLO = re.compile(r"^Art(?:[íi]culo|\.)\s*(\d+[A-Za-z0-9\.\-]*?)\s*[\.\-–—]*\s*$")
RE_TITULO_SOLO = re.compile(r"^[A-ZÁÉÍÓÚÑ¿][^\.\n]{2,90}\.\s*[-–—]\s*$")
_RE_SOLO_MAYUS = re.compile(r"^[A-ZÁÉÍÓÚÑ0-9 ,;:\.\-–—()«»\"“”/]+$")
_TIPO_ENCABEZADO = (("libro", "LIBRO"), ("titulo", "T"), ("capitulo", "CAP"), ("seccion", "SEC"), ("parrafo", "PAR"))
_ORDEN_CONTEXTO = ("libro", "titulo", "capitulo", "seccion", "parrafo")


def _siguiente_literal(letra: str) -> list[str]:
    """Letras aceptadas tras `letra` (con o sin ñ, que no siempre se usa)."""
    if letra not in ALFABETO:
        return []
    i = ALFABETO.index(letra)
    sig = [ALFABETO[i + 1]] if i + 1 < len(ALFABETO) else ["aa"]
    if sig[0] == "ñ" and i + 2 < len(ALFABETO):
        sig.append(ALFABETO[i + 2])
    return sig


def _tipo_encabezado(par: str) -> str:
    p = par.upper()
    for tipo, pref in _TIPO_ENCABEZADO:
        if p.startswith(pref):
            if tipo == "titulo" and not p.startswith(("TÍTULO", "TITULO")):
                continue
            return tipo
    return "capitulo"


def _linea_de_formula_resolutiva(lineas) -> int | None:
    """Índice de la primera línea con la fórmula resolutiva (RESUELVE, EXPIDE, ACUERDA, DECRETA), si antes de ella hay una
    sección de considerandos reconocible (CONSIDERANDO/VISTOS/ANTECEDENTES o un «Que,»). Sin esa evidencia no se asume preámbulo:
    una fórmula suelta en el cuerpo no debe borrar artículos."""
    hay_considerandos = False
    for idx, _, par in lineas:
        p = par.strip()
        if RE_SEC_DISPOSITIVA.match(p):
            return idx if hay_considerandos else None
        if RE_SEC_CONSIDERANDO.match(p) or RE_QUE.match(p):
            hay_considerandos = True
    return None


class _Constructor:
    def __init__(self, texto: str, doc_id: str, mapa_paginas, distinguir_citas: bool = True):
        self.texto, self.doc_id, self.mapa = texto, doc_id, mapa_paginas
        self.distinguir_citas = distinguir_citas                 # distingue una cita a un artículo de otra norma de un rótulo propio (citas.py); activada por defecto
        self.previa: str | None = None                         # línea anterior del texto limpio
        self.ultimo_articulo: int | None = None
        self.seccion_disp: str | None = None                   # General | Transitoria | Final | Derogatoria…
        self.seccion_disp_titulo: str | None = None            # el encabezado tal como aparece: «Disposiciones generales», «Disposición derogatoria»
        self.nodos: dict[str, Nodo] = {}
        self.contexto: dict[str, str] = {}
        self.seccion_acto, self.considerandos_explicitos, self.vio_articulo = "dispositivo", False, False
        self.raiz = self._crear(Nodo(doc_id, "norma", None, None, [], "", "", tipo_unidad="cuerpo"))
        self.art = self.num = self.sub = self.lit = None
        self.n_disp = 0
        self.numerales: dict[tuple[str, str], Nodo] = {}      # (id del padre, etiqueta) -> numeral
        self.subnumerales: dict[tuple[str, str], Nodo] = {}   # (id del artículo, etiqueta "2.1") -> subnumeral
        self.ultimo_sub: dict[str, int] = {}                  # por padre (numeral o subnumeral): último índice usado
        self.ultimo_num: dict[str, int] = {}         # por artículo
        self.ultimo_lit: dict[str, str] = {}         # por padre (numeral o artículo)

    # -- utilidades
    def _crear(self, n: Nodo) -> Nodo:
        base, k = n.id, 1
        while n.id in self.nodos:
            k += 1
            n.id = f"{base}~{k}"
        if k > 1:
            n.banderas.append("id_duplicado")
        self.nodos[n.id] = n
        return n

    def _hijo(self, padre: Nodo, nivel: str, etiqueta: str, span, pagina, *, tipo_unidad="cuerpo", titulo=None, ruta=None,
              segmento_id=None) -> Nodo:
        n = Nodo(f"{padre.id}/{segmento_id}", nivel, etiqueta, padre.id, [span] if span[1] > span[0] else [], "", ruta or "",
                 tipo_unidad=tipo_unidad, titulo=titulo, contexto=dict(self.contexto), pagina=pagina,
                 seccion_acto=self.seccion_acto, ruta_jerarquica=[*padre.ruta_jerarquica, str(etiqueta)])
        n = self._crear(n)
        padre.hijos.append(n.id)
        return n

    def _agregar_texto(self, nodo: Nodo, ini: int, fin: int) -> None:
        if fin <= ini:
            return
        if nodo.spans and nodo.spans[-1][1] + 1 >= ini:       # línea contigua: se extiende el tramo
            nodo.spans[-1] = (nodo.spans[-1][0], fin)
        else:
            nodo.spans.append((ini, fin))

    def _profundo(self) -> Nodo:
        for n in (self.lit, self.sub, self.num, self.art):
            if n is not None:
                return n
        return self.raiz

    def _cerrar_unidad(self) -> None:
        self.art = self.num = self.sub = self.lit = None

    # -- procesamiento
    def correr(self) -> ArbolNorma:
        lineas, pos = [], 0
        for idx, par in enumerate(self.texto.split("\n")):
            lineas.append((idx, pos, par))
            pos += len(par) + 1
        formula = _linea_de_formula_resolutiva(lineas)
        i = 0
        while i < len(lineas):
            idx, ini_par, par_raw = lineas[i]
            i += 1
            par = par_raw.lstrip()
            if not par.strip():
                continue
            ini_par += len(par_raw) - len(par)
            par = par.rstrip()
            fin_par = ini_par + len(par)
            pagina = self.mapa[idx]["pagina"] if self.mapa and idx < len(self.mapa) else None
            if formula is not None and idx < formula:         # antes de la fórmula resolutiva todo es contexto: sin nodos de artículo
                self.seccion_acto = "considerandos"
                if RE_SEC_CONSIDERANDO.match(par):
                    self.considerandos_explicitos = True
                    continue
                self._agregar_texto(self.raiz, ini_par, fin_par)
                continue
            if RE_SEC_CONSIDERANDO.match(par):
                self.seccion_acto, self.considerandos_explicitos = "considerandos", True
                continue
            if RE_SEC_DISPOSITIVA.match(par):
                self.seccion_acto = "dispositivo"
                if len(par.split()) <= 2:
                    continue
            elif RE_SEC_ANEXO.match(par):
                self.seccion_acto = "anexo"
            elif self.seccion_acto == "dispositivo" and not self.vio_articulo and RE_QUE.match(par):
                self.seccion_acto = "considerandos"
            previa, self.previa = self.previa, par
            m_sd = RE_SEC_DISPOSICIONES.match(par)
            if m_sd:
                self.seccion_disp = _seccion_de_disposicion(m_sd.group(1))
                self.seccion_disp_titulo = par.strip(" :.").capitalize()
                self.contexto = {"disposiciones": self.seccion_disp}      # las disposiciones no pertenecen al último capítulo
                self._cerrar_unidad()
                self.raiz.estructura.append((ini_par, fin_par))
                continue
            if RE_ENCABEZADO.match(par):
                tipo = _tipo_encabezado(par)
                nombre = par[:120]
                if i < len(lineas):                      # el nombre del título/capítulo suele ir en la línea siguiente
                    sig = lineas[i][2].strip()
                    if sig and len(sig) <= 120 and _RE_SOLO_MAYUS.match(sig) and not RE_ENCABEZADO.match(sig) \
                            and _quitar_etiqueta(sig)[0] == "parrafo":
                        nombre, i = f"{nombre} {sig}", i + 1
                for t in _ORDEN_CONTEXTO[_ORDEN_CONTEXTO.index(tipo):]:
                    self.contexto.pop(t, None)
                self.contexto[tipo] = nombre
                self._cerrar_unidad()
                continue
            nivel, art, desp, contenido = _quitar_etiqueta(par)
            if nivel == "articulo" and self.distinguir_citas and es_cita_de_articulo(par, previa, self.ultimo_articulo)[0]:
                nivel, art, desp, contenido = "parrafo", None, 0, par        # cita a un artículo de otra norma: sigue siendo texto del nodo actual
            if nivel == "disposicion":                                      # «PRIMERA. - En el término…»: el guion tras la etiqueta no es texto
                m_d = re.match(r"^\s*[-–—]\s+", par[desp:])
                desp += m_d.end() if m_d else 0
            ini_c, fin_c = ini_par + desp, fin_par
            m_sub = RE_SUBNUMERAL.match(par) if nivel == "parrafo" else None
            if m_sub and self._subnumeral(m_sub.group(1), ini_par, ini_par + m_sub.end(), fin_par, pagina):
                continue
            m_solo = RE_ROTULO_SOLO.match(par) if nivel == "parrafo" else None
            if m_solo:
                self._articulo_suelto(m_solo.group(1).rstrip(".-"), ini_par, fin_par, pagina)
                continue
            if nivel == "articulo":
                self._articulo(art, par, ini_c, fin_c, pagina)
            elif nivel == "disposicion":
                self._disposicion(par, ini_c, fin_c, pagina)
            elif nivel == "numeral":
                self._numeral(int(RE_NUMERAL.match(par).group(1)), ini_c, fin_c, pagina, ini_par)
            elif nivel == "literal":
                self._literal(RE_LITERAL.match(par).group(1), ini_c, fin_c, pagina)
            else:
                nodo = self._profundo()
                if nivel == "parrafo" and nodo.nivel == "articulo" and "rotulo_suelto" in nodo.banderas and not nodo.spans \
                        and nodo.titulo is None:
                    t = RE_TITULO_ART.match(par)             # «Ámbito. - Las disposiciones…»: título y cuerpo en la misma línea
                    if t:
                        nodo.titulo = t.group(1).strip()
                        nodo.estructura.append((ini_par, ini_par + t.end()))
                        self._agregar_texto(nodo, ini_par + t.end(), fin_par)
                        continue
                    if RE_TITULO_SOLO.match(par):            # «Objetivo. -» solo: el cuerpo viene en las líneas siguientes
                        nodo.titulo = par.rstrip(" .-–—").strip()
                        nodo.estructura.append((ini_par, fin_par))
                        continue
                if nivel == "vineta" and "vineta_absorbida" not in nodo.banderas:
                    nodo.banderas.append("vineta_absorbida")
                if nivel == "parrafo" and nodo.nivel in ("numeral", "subnumeral", "literal") and par[:1].isupper()                         and self.texto[nodo.spans[-1][0]:nodo.spans[-1][1]].rstrip().endswith(".")                         and "posible_cierre_de_articulo" not in nodo.banderas:
                    nodo.banderas.append("posible_cierre_de_articulo")
                self._agregar_texto(nodo, ini_par if nivel == "parrafo" else ini_c, fin_c)
        return self._cerrar()

    def _articulo(self, etiqueta: str, par: str, ini: int, fin: int, pagina) -> None:
        m = RE_ARTICULO.match(par)
        titulo = None
        cuerpo = m.group(2)
        t = RE_TITULO_ART.match(cuerpo)
        if t:
            titulo = t.group(1).strip()
        if self.seccion_acto == "considerandos" and not self.considerandos_explicitos:
            self.seccion_acto = "dispositivo"
        if self.seccion_acto == "dispositivo":
            self.vio_articulo = True
        self.art = self._hijo(self.raiz, "articulo", etiqueta, (ini, fin), pagina, tipo_unidad="articulo", titulo=titulo,
                              ruta=f"Art. {etiqueta}", segmento_id=f"art-{etiqueta}")
        self.ultimo_articulo = int(re.match(r"\d+", etiqueta).group(0)) if re.match(r"\d+", etiqueta) else self.ultimo_articulo
        self.num = self.sub = self.lit = None
        self.ultimo_num[self.art.id] = 0

    def _articulo_suelto(self, etiqueta: str, ini: int, fin: int, pagina) -> None:
        """Artículo cuyo rótulo está solo en su línea: nodo sin texto propio todavía; la bandera `rotulo_suelto` lo deja a la vista."""
        if self.seccion_acto == "considerandos" and not self.considerandos_explicitos:
            self.seccion_acto = "dispositivo"
        if self.seccion_acto == "dispositivo":
            self.vio_articulo = True
        self.art = self._hijo(self.raiz, "articulo", etiqueta, (ini, ini), pagina, tipo_unidad="articulo", ruta=f"Art. {etiqueta}",
                              segmento_id=f"art-{etiqueta}")
        self.art.banderas.append("rotulo_suelto")
        self.art.estructura.append((ini, fin))
        self.num = self.sub = self.lit = None
        self.ultimo_num[self.art.id] = 0

    def _disposicion(self, par: str, ini: int, fin: int, pagina) -> None:
        self.n_disp += 1
        m = RE_DISPOSICION.match(par)
        rotulo = m.group(0).strip(" .-–—:") if m else f"disposicion {self.n_disp}"
        en_rotulo = _RE_SECCION_EN_ROTULO.search(rotulo)
        if en_rotulo:                                              # «DISPOSICIÓN TRANSITORIA PRIMERA.-»: la sección va en el propio rótulo
            self.seccion_disp = _seccion_de_disposicion(en_rotulo.group(1))
        # La ruta lleva el encabezado de la sección («Disposiciones generales > Primera»), como en las referencias validadas; la sección también va en `contexto`.
        ruta = rotulo if (en_rotulo or not self.seccion_disp_titulo) else f"{self.seccion_disp_titulo} > {rotulo}"
        self.art = self._hijo(self.raiz, "articulo", rotulo, (ini, fin), pagina, tipo_unidad="disposicion",
                              ruta=ruta, segmento_id=f"disp-{self.n_disp}")
        if self.seccion_disp:
            self.art.contexto["disposiciones"] = self.seccion_disp
        self.num = self.sub = self.lit = None
        self.ultimo_num[self.art.id] = 0

    def _numeral(self, n: int, ini: int, fin: int, pagina, ini_linea: int) -> None:
        padre = self.art or self.raiz
        previo = self.ultimo_num.get(padre.id, 0)
        banderas = []
        if self.num is not None and self.num.parent_id == padre.id and n == previo + 1:
            pass
        elif self.num is None or self.num.parent_id != padre.id:
            if n != 1:
                banderas.append("numeracion_no_inicia_en_1")
        else:
            if n == 1 and self.lit is not None:
                self._agregar_texto(self.lit, ini_linea, fin)   # se conserva la etiqueta "1." como parte del texto
                if "subenumeracion_absorbida" not in self.lit.banderas:
                    self.lit.banderas.append("subenumeracion_absorbida")
                return
            banderas.append("numeracion_reiniciada" if n == 1 else "salto_numeracion")
        nodo = self._hijo(padre, "numeral", str(n), (ini, fin), pagina,
                          ruta=f"{padre.ruta} > {n}" if padre.ruta else str(n), segmento_id=f"num-{n}")
        nodo.banderas.extend(banderas)
        self.num, self.sub, self.lit = nodo, None, None
        self.numerales[(padre.id, str(n))] = nodo
        self.ultimo_num[padre.id] = n

    def _subnumeral(self, etiqueta: str, ini_linea: int, ini: int, fin: int, pagina) -> bool:
        """Numeración decimal («2.1.», «2.10.», «7.1»). Dos casos, por la regla de la autora (2026-10-26):
          - el prefijo es el NÚMERO DEL ARTÍCULO («7.1» … «7.10» en el Art. 7): son los NUMERALES 1…n del artículo escritos con prefijo (nivel `numeral`, etiqueta «7.1»);
          - el prefijo es otro («2.1» en el Art. 36): SUBNUMERALES del numeral con ese número (nivel `subnumeral`), y los literales cuelgan del subnumeral.
        Las etiquetas son texto («2.10» no es «2.1»). Si hay en el artículo un numeral con la etiqueta del prefijo, prima el subnumeral (más específico).
        Devuelve False si NO es plausible como tal (p. ej. «1.500 usuarios» al comienzo de un párrafo): la línea sigue siendo texto del nodo actual.
        Plausible = existe su padre y su índice es el siguiente (o salta a lo sumo 2)."""
        if self.art is None:
            return False
        partes = etiqueta.split(".")
        etq_padre = ".".join(partes[:-1])
        if len(partes) == 2 and partes[0] == str(self.art.etiqueta) and (self.art.id, partes[0]) not in self.numerales:
            padre, nivel = self.art, "numeral"
        else:
            padre, nivel = self.numerales.get((self.art.id, etq_padre)) or self.subnumerales.get((self.art.id, etq_padre)), "subnumeral"
        if padre is None:
            return False
        indice = int(partes[-1])
        previo = self.ultimo_sub.get(padre.id, 0)
        if not previo + 1 <= indice <= previo + 3 or (previo == 0 and indice != 1):
            return False
        nodo = self._hijo(padre, nivel, etiqueta, (ini, fin), pagina, ruta=f"{padre.ruta} > {etiqueta}",
                          segmento_id=f"{'num' if nivel == 'numeral' else 'sub'}-{etiqueta}")
        if indice != previo + 1:
            nodo.banderas.append("salto_subnumeracion")
        if nivel == "numeral":
            nodo.banderas.append("numeral_con_prefijo")
            self.num, self.sub, self.lit = nodo, None, None
            self.numerales[(self.art.id, etiqueta)] = nodo
        else:
            self.sub, self.lit = nodo, None
            self.subnumerales[(self.art.id, etiqueta)] = nodo
        self.ultimo_sub[padre.id] = indice
        return True

    def _literal(self, letra: str, ini: int, fin: int, pagina) -> None:
        padre = self.sub or self.num or self.art or self.raiz
        previo = self.ultimo_lit.get(padre.id)
        banderas = []
        if previo is None:
            if letra != "a":
                banderas.append("literal_no_inicia_en_a")
        elif letra == "a":
            banderas.append("lista_reiniciada")
        elif letra not in _siguiente_literal(previo):
            banderas.append("salto_literal")
        nodo = self._hijo(padre, "literal", letra, (ini, fin), pagina,
                          ruta=f"{padre.ruta} > {letra})" if padre.ruta else f"{letra})", segmento_id=f"lit-{letra}")
        nodo.banderas.extend(banderas)
        self.lit = nodo
        self.ultimo_lit[padre.id] = letra

    def _cerrar(self) -> ArbolNorma:
        def completar(n: Nodo) -> int:
            n.texto = "\n".join(self.texto[a:b] for a, b in n.spans)
            fin = max([b for _, b in n.spans], default=0)
            for h in n.hijos:
                fin = max(fin, completar(self.nodos[h]))
            n.char_fin = fin
            return fin
        completar(self.raiz)
        self.raiz.ruta = ""
        return ArbolNorma(self.doc_id, self.nodos, self.raiz.id, len(self.texto))


def construir_arbol(texto: str, doc_id: str, mapa_paginas: list[dict] | None = None, *, distinguir_citas: bool = True) -> ArbolNorma:
    """Árbol jerárquico del documento. Los offsets son posiciones sobre `texto`. `distinguir_citas` (por defecto, sí) activa la distinción entre rótulo de artículo y cita (citas.py)."""
    return _Constructor(texto, doc_id, mapa_paginas, distinguir_citas).correr()
