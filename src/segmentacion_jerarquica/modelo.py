"""Modelo de la segmentación jerárquica: norma > artículo > numeral > subnumeral > literal.

Es un paquete aparte de `src/segment/` (que produce los fragmentos de la Fase 1 y no se modifica). Los offsets son
posiciones sobre el MISMO texto limpio (`data/interim/textos/<doc_id>.txt`), así que un nodo puede cotejarse con un
fragmento existente sin recalcular nada.

Un nodo tiene texto propio (`spans`): la etiqueta estructural ("Art. 5.-", "3.", "a)") queda fuera, como en el
segmentador actual. Los hijos no están dentro de `spans` del padre; `char_fin` es el fin del subárbol completo. `spans` puede tener
varios tramos si hay texto propio separado por líneas que no le pertenecen.

Vigencia (versión, reformas, derogatorias) son CAMPOS, no inferencias: nacen vacíos y `estado_vigencia` es
"desconocida". Poblarlos requiere una fuente (p. ej. Registro Oficial) y una decisión posterior; este módulo solo
fija la forma y valida lo que alguien escriba.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

NIVELES = ("norma", "articulo", "numeral", "subnumeral", "literal")
ESTADOS_VIGENCIA = ("desconocida", "vigente", "reformada", "derogada_parcial", "derogada")
TIPOS_UNIDAD = ("cuerpo", "articulo", "disposicion")   # `disposicion`: transitoria/general/final/derogatoria (nivel articulo)


class VigenciaInvalida(ValueError):
    pass


def _fecha_ok(valor, campo: str) -> None:
    if valor is None:
        return
    try:
        dt.date.fromisoformat(str(valor)[:10])
    except ValueError as e:
        raise VigenciaInvalida(f"{campo} no es una fecha ISO: {valor!r}") from e


@dataclass
class Vigencia:
    version: str | None = None
    fecha_publicacion: str | None = None
    fecha_vigencia_desde: str | None = None
    estado_vigencia: str = "desconocida"
    reformas: list[dict] = field(default_factory=list)         # {norma_reformadora, fecha, alcance?, fuente?}
    derogatorias: list[dict] = field(default_factory=list)     # {norma_derogante, fecha, alcance?, fuente?}

    def validar(self) -> None:
        if self.estado_vigencia not in ESTADOS_VIGENCIA:
            raise VigenciaInvalida(f"estado_vigencia debe ser uno de {ESTADOS_VIGENCIA}, no {self.estado_vigencia!r}")
        if self.version is not None and (not isinstance(self.version, str) or not self.version.strip()):
            raise VigenciaInvalida("version debe ser texto no vacío o None")
        _fecha_ok(self.fecha_publicacion, "fecha_publicacion")
        _fecha_ok(self.fecha_vigencia_desde, "fecha_vigencia_desde")
        for nombre, items, clave in (("reformas", self.reformas, "norma_reformadora"),
                                     ("derogatorias", self.derogatorias, "norma_derogante")):
            if not isinstance(items, list) or any(not isinstance(i, dict) for i in items):
                raise VigenciaInvalida(f"{nombre} debe ser una lista de objetos")
            for i in items:
                if not str(i.get(clave, "")).strip():
                    raise VigenciaInvalida(f"cada elemento de {nombre} requiere {clave!r}")
                _fecha_ok(i.get("fecha"), f"{nombre}.fecha")
        if self.estado_vigencia == "desconocida" and (self.reformas or self.derogatorias):
            raise VigenciaInvalida("con reformas o derogatorias registradas el estado no puede ser 'desconocida'")

    def a_dict(self) -> dict:
        return {"version": self.version, "fecha_publicacion": self.fecha_publicacion,
                "fecha_vigencia_desde": self.fecha_vigencia_desde, "estado_vigencia": self.estado_vigencia,
                "reformas": list(self.reformas), "derogatorias": list(self.derogatorias)}


@dataclass
class Nodo:
    id: str
    nivel: str                              # NIVELES
    etiqueta: str | None                    # "5" (articulo), "3" (numeral), "2.1" (subnumeral), "c" (literal); SIEMPRE texto: "2.10" != "2.1"
    parent_id: str | None
    spans: list[tuple[int, int]]            # texto propio, sin la etiqueta estructural
    texto: str
    ruta: str                               # "Art. 12 > 3 > c)"
    tipo_unidad: str = "cuerpo"             # TIPOS_UNIDAD
    titulo: str | None = None               # título del artículo ("Objeto")
    contexto: dict = field(default_factory=dict)   # libro/titulo/capitulo/seccion vigentes al abrir el nodo
    pagina: int | None = None
    seccion_acto: str = "dispositivo"       # considerandos | dispositivo | anexo
    hijos: list[str] = field(default_factory=list)
    vigencia: Vigencia = field(default_factory=Vigencia)
    banderas: list[str] = field(default_factory=list)   # anomalías detectadas al construir (no son error por sí solas)
    estructura: list[tuple[int, int]] = field(default_factory=list)   # líneas de rótulo o título consumidas como estructura (no son texto)
    char_fin: int = 0                       # fin del subárbol
    ruta_jerarquica: list[str] = field(default_factory=list)   # etiquetas desde el artículo, como texto: ["36", "2", "2.1", "a"]

    @property
    def char_start(self) -> int:
        return self.spans[0][0] if self.spans else self.char_fin

    def a_dict(self) -> dict:
        return {"id": self.id, "nivel": self.nivel, "etiqueta": self.etiqueta, "parent_id": self.parent_id,
                "spans": [list(s) for s in self.spans], "char_start": self.char_start, "char_fin": self.char_fin,
                "texto": self.texto, "ruta": self.ruta, "tipo_unidad": self.tipo_unidad, "titulo": self.titulo,
                "contexto": dict(self.contexto), "pagina": self.pagina, "seccion_acto": self.seccion_acto,
                "hijos": list(self.hijos), "vigencia": self.vigencia.a_dict(), "banderas": list(self.banderas),
                "estructura": [list(e) for e in self.estructura], "ruta_jerarquica": list(self.ruta_jerarquica)}


@dataclass
class ArbolNorma:
    doc_id: str
    nodos: dict[str, Nodo]
    raiz_id: str
    n_caracteres: int

    @property
    def raiz(self) -> Nodo:
        return self.nodos[self.raiz_id]

    def recorrer(self):
        """Nodos en orden de documento (preorden)."""
        pila = [self.raiz_id]
        while pila:
            n = self.nodos[pila.pop()]
            yield n
            pila.extend(reversed(n.hijos))

    def articulos(self) -> list[Nodo]:
        return [n for n in self.recorrer() if n.nivel == "articulo"]

    def validar(self) -> None:
        for n in self.nodos.values():
            n.vigencia.validar()

    def a_dict(self) -> dict:
        return {"doc_id": self.doc_id, "raiz_id": self.raiz_id, "n_caracteres": self.n_caracteres,
                "nodos": [n.a_dict() for n in self.recorrer()]}
