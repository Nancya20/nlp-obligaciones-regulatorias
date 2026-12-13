"""Referencia manual de estructura: borrador revisable, lectura de la revisión y comparación contra un árbol.

Flujo (3 documentos: una ley, un reglamento, una resolución):
  1. `borrador_markdown` escribe el árbol que produjo el parser como lista de verificación, cada nodo con su
     identificador, la línea del texto limpio y el comienzo del texto, para cotejarlo con el PDF.
  2. Quien valida marca cada línea: `[x]` correcto, `[!]` incorrecto (con un comentario tras `=>`), y lista bajo
     "Nodos que faltan" lo que el borrador no tiene. Las líneas en blanco `[ ]` cuentan como sin revisar.
  3. `leer_checklist` resume esa revisión (exactitud del borrador). La referencia final se arma aplicando las
     correcciones y se guarda con `a_referencia` (solo estructura: nivel, ruta, padre, inicio; sin texto).
  4. `comparar` mide cualquier árbol (parser actual, Docling) contra la referencia, por separado de las invariantes.

La exactitud del BORRADOR contra la revisión mide al parser; no se mezcla con las invariantes automáticas.
"""
from __future__ import annotations

import re

from .modelo import ArbolNorma, Nodo

_RE_LINEA = re.compile(r"^\s*- \[( |x|X|!)\]\s+`([^`]+)`(.*)$")
_ENCABEZADO_FALTAN = "## Nodos que faltan"
_RE_FALTANTE = re.compile(r"^-\s*(?:\[!\]\s*)?(?:FALTA:\s*)?(?:Art\.|Disposici[óo]n|Disposiciones)[^|]*\|")


def _linea_de(texto: str, pos: int) -> int:
    return texto.count("\n", 0, pos) + 1


def nodos_en_alcance(arbol: ArbolNorma, patron_titulo: str | None = None, articulos: tuple[str, str] | None = None) -> list[Nodo]:
    """Nodos (sin la raíz) en orden de documento; con `patron_titulo` solo los cuyo contexto de título lo cumple; con `articulos=("1", "19")` solo los de los artículos
    desde la etiqueta «1» hasta la «19» inclusive (en el orden del documento), con todos sus descendientes."""
    rx = re.compile(patron_titulo) if patron_titulo else None
    out, activo, terminado = [], articulos is None, False
    for n in arbol.recorrer():
        if n.nivel == "norma":
            continue
        if articulos is not None and n.nivel == "articulo":
            if terminado:
                break                                                   # llegó el artículo siguiente al último del tramo
            if n.tipo_unidad == "articulo" and n.etiqueta == articulos[0]:
                activo = True
        if not activo:
            continue
        if rx and not rx.search(n.contexto.get("titulo", "")):
            continue
        out.append(n)
        if articulos is not None and n.nivel == "articulo" and n.tipo_unidad == "articulo" and n.etiqueta == articulos[1]:
            terminado = True
    return out


def borrador_markdown(arbol: ArbolNorma, texto: str, *, ruta_texto: str, alcance: str = "completo",
                      patron_titulo: str | None = None, articulos: tuple[str, str] | None = None, notas: list[str] | None = None) -> str:
    nodos = nodos_en_alcance(arbol, patron_titulo, articulos)
    cab = [f"# Borrador de referencia — {arbol.doc_id}", "",
           f"- Alcance: {alcance}", f"- Texto limpio: `{ruta_texto}` (L = número de línea de ese archivo)", *[f"- {x}" for x in (notas or [])],
           f"- Nodos del borrador: {len(nodos)} "
           f"({sum(n.nivel == 'articulo' for n in nodos)} artículos/disposiciones, "
           f"{sum(n.nivel == 'numeral' for n in nodos)} numerales, {sum(n.nivel == 'subnumeral' for n in nodos)} subnumerales, {sum(n.nivel == 'literal' for n in nodos)} literales)", "",
           "## Cómo revisar", "",
           "Cada línea es un nodo que propone el parser. Cotéjelo con el PDF y marque:", "",
           "- `[x]` correcto: existe, su nivel y su padre son los del PDF, y su texto empieza donde dice.",
           "- `[!]` incorrecto: agregue `=> comentario` (p. ej. `=> es literal del numeral 3`, `=> el corte es antes`).",
           "- `⚑` indica que el parser dudó (bandera); es solo una pista de dónde mirar primero.",
           "- **Revise también dónde TERMINA cada nodo**, no solo dónde empieza: que no arrastre un encabezado («DISPOSICIONES GENERALES»), el párrafo de cierre del artículo ni el comienzo del nodo siguiente. "
           "Si el final es erróneo, marque `[!]` y escriba `=> final: sobra «el texto que sobra»`.", "",
           f"Lo que el borrador NO tiene va al final, bajo «{_ENCABEZADO_FALTAN[3:]}», una línea por nodo "
           "(`- Art. 12 > 3 | falta el numeral 3 | empieza «…»`).", "", "## Árbol", ""]
    cuerpo = []
    for n in nodos:
        sangria = "  " * (len(n.ruta_jerarquica) - 1)
        titulo = f" «{n.titulo}»" if n.titulo else ""
        bandera = f" ⚑{','.join(n.banderas)}" if n.banderas else ""
        ini = " ".join(n.texto.split())[:90]
        cuerpo.append(f"{sangria}- [ ] `{n.id}` {n.ruta}{titulo} · L{_linea_de(texto, n.char_start)} · «{ini}»{bandera}")
    return "\n".join(cab + cuerpo + ["", _ENCABEZADO_FALTAN, "", ""])


def desescapar_markdown(md: str) -> str:
    """Un editor de Markdown puede reescribir el archivo escapando caracteres (guion, comilla invertida, corchete): se quitan para que el lector reconozca las líneas."""
    return re.sub(r"\\([\\`*_{}\[\]()#+\-.!>|~])", r"\1", md)


def leer_checklist(md: str) -> dict:
    """Resume la revisión: ids correctos, incorrectos (con comentario), sin revisar y nodos faltantes."""
    md = desescapar_markdown(md)
    ok, mal, sin = [], [], []
    faltan, notas = [], []
    en_faltan = False
    for ln in md.splitlines():
        if ln.strip().lstrip("*_ ").startswith(_ENCABEZADO_FALTAN):          # un editor puede envolver el título en negrita: «**## Nodos que faltan**»
            en_faltan = True
            continue
        if en_faltan:
            s = ln.strip()
            # solo cuentan las líneas con forma de nodo («- Art. 12 > 3 | …», «- [!] FALTA: Art. 7 > 7.1 | …»); las notas de la revisión van aparte
            if _RE_FALTANTE.match(s):
                faltan.append(s[2:])
            elif s.startswith("- ") and len(s) > 2:
                notas.append(s[2:])
            continue
        m = _RE_LINEA.match(ln)
        if not m:
            continue
        marca, id_, resto = m.groups()
        if marca in ("x", "X"):
            ok.append(id_)
        elif marca == "!":
            mal.append((id_, resto.split("=>", 1)[1].strip() if "=>" in resto else ""))
        else:
            sin.append(id_)
    revisados = len(ok) + len(mal)
    return {"correctos": ok, "incorrectos": mal, "sin_revisar": sin, "faltan": faltan, "notas": notas, "n_revisados": revisados,
            "exactitud_borrador": (len(ok) / revisados) if revisados else None,
            "recall_borrador": (len(ok) / (len(ok) + len(faltan) + len(mal))) if (ok or mal or faltan) else None}


def a_referencia(arbol: ArbolNorma, patron_titulo: str | None = None) -> list[dict]:
    """Estructura sin texto: nivel, ruta, ruta del padre y comienzo (offset en el texto limpio)."""
    out = []
    for n in nodos_en_alcance(arbol, patron_titulo):
        padre = arbol.nodos[n.parent_id]
        out.append({"nivel": n.nivel, "ruta": n.ruta, "padre_ruta": padre.ruta or None, "char_start": n.char_start})
    return out


def _articulo_raiz(ruta: str) -> str:
    return ruta.split(" > ", 1)[0]


def comparar(arbol: ArbolNorma, referencia: list[dict], *, tolerancia_chars: int = 0) -> dict:
    """Compara los nodos de `arbol` contra `referencia` dentro del mismo alcance (los artículos raíz de la referencia).

    Un nodo coincide si tiene el mismo (nivel, ruta). Sobre los que coinciden se mide si el padre y el comienzo
    también coinciden (el comienzo con `tolerancia_chars`; 0 = exacto)."""
    raices = {_articulo_raiz(r["ruta"]) for r in referencia}
    candidatos = [n for n in arbol.recorrer() if n.nivel != "norma" and _articulo_raiz(n.ruta) in raices]
    ref = {(r["nivel"], r["ruta"]): r for r in referencia}
    cand = {(n.nivel, n.ruta): n for n in candidatos}
    comunes = ref.keys() & cand.keys()
    tp = len(comunes)
    prec = tp / len(cand) if cand else 0.0
    rec = tp / len(ref) if ref else 0.0
    padre_ok = sum(1 for k in comunes if (arbol.nodos[cand[k].parent_id].ruta or None) == ref[k]["padre_ruta"])
    inicio_ok = sum(1 for k in comunes if abs(cand[k].char_start - ref[k]["char_start"]) <= tolerancia_chars)
    return {"n_referencia": len(ref), "n_candidato": len(cand), "coinciden": tp,
            "precision": prec, "recall": rec, "f1": (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0,
            "exactitud_padre": padre_ok / tp if tp else None, "exactitud_inicio": inicio_ok / tp if tp else None,
            "faltan": sorted(ref.keys() - cand.keys())[:20], "sobran": sorted(cand.keys() - ref.keys())[:20]}


PATRON_LOT = r"^T[ÍI]TULO (?:V|VI)\b"          # Título V (Títulos habilitantes) + Título VI (Régimen tarifario)


def main() -> None:
    import argparse
    from pathlib import Path

    import pandas as pd

    from .arnes import LISTA, RAIZ, cargar_lista, exigir_permitidos
    from .parser import construir_arbol

    ap = argparse.ArgumentParser(description="Genera los borradores de referencia manual (3 documentos).")
    ap.add_argument("--salida", type=Path, default=RAIZ / "experiments" / "segmentacion" / "referencia")
    a = ap.parse_args()
    ref = cargar_lista(LISTA)["referencia_manual"]
    ids = [v["doc_id"] for v in ref.values()]
    exigir_permitidos(ids, pd.read_parquet(RAIZ / "data" / "interim" / "inventario_docs.parquet"))   # antes de leer texto
    a.salida.mkdir(parents=True, exist_ok=True)
    for rol, v in ref.items():
        d = v["doc_id"]
        texto = (RAIZ / "data" / "interim" / "textos" / f"{d}.txt").read_text(encoding="utf-8")
        arbol = construir_arbol(texto, d)
        patron = PATRON_LOT if rol == "ley" else None
        md = borrador_markdown(arbol, texto, ruta_texto=f"data/interim/textos/{d}.txt", alcance=v["alcance"], patron_titulo=patron)
        (a.salida / f"{d}_borrador.md").write_text(md, encoding="utf-8")
        print(f"{rol:<11}{d}  nodos={len(nodos_en_alcance(arbol, patron))}  -> {a.salida / (d + '_borrador.md')}")


if __name__ == "__main__":
    main()
