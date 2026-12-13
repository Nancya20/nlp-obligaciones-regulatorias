"""Regenera los borradores de referencia con el parser nuevo CONSERVANDO las marcas de la autora en los nodos que no cambian.

Entrada: el `<doc>_validada.md` (sus marcas; NO se modifica) y el árbol que produjo el parser con el que se generó el borrador que validó (commit 7b988e4, reconstruido con `git archive` en un
directorio temporal). Salida: `<doc>_borrador_v2.md`, con la misma forma de lista de verificación:
  - un nodo cuyo id, ruta y texto completo son idénticos a los del árbol anterior hereda su marca (`[x]` o `[!]` con su comentario): no hay que volver a revisarlo;
  - un nodo nuevo o modificado queda `[ ]` y lleva `⚑NUEVO` o `⚑MODIFICADO(ruta|texto)` (y, si tenía marca, `antes: [!] <comentario>`): solo esos se revisan;
  - los nodos de su validación que ya no existen (p. ej. el `art-41` falso) se listan aparte.
Sin conservar marcas no se podría saber qué se ha revisado; con ellas, revisar el borrador nuevo cuesta solo los nodos señalados.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from .modelo import ArbolNorma
from .referencia import PATRON_LOT, _linea_de, desescapar_markdown, nodos_en_alcance

RAIZ = Path(__file__).resolve().parents[2]
COMMIT_PARSER_VALIDADO = "7b988e4"            # parser con el que se generaron los borradores que la autora validó
_RE_NODO = re.compile(r"^(?P<sang>\s*)-\s*\[(?P<m>[xX! ])\]\s+`(?P<id>[^`]+)`\s+(?P<ruta>.+?)\s+·\s+L(?P<l>\d+)\s+·\s+«(?P<ini>.*?)»(?P<resto>.*)$")


def huella(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()[:16]


def arbol_a_huellas(arbol: ArbolNorma) -> dict[str, dict]:
    return {n.id: {"ruta": n.ruta, "texto": huella(n.texto), "nivel": n.nivel} for n in arbol.recorrer() if n.nivel != "norma"}


def arboles_del_parser_validado(documentos: list[str], dir_textos: Path = RAIZ / "data" / "interim" / "textos", commit: str = COMMIT_PARSER_VALIDADO) -> dict[str, dict]:
    """Huellas por nodo del árbol que daba el parser del `commit` sobre cada documento (se ejecuta en un directorio temporal; no toca el repositorio)."""
    with tempfile.TemporaryDirectory() as td:
        tar = subprocess.run(["git", "-C", str(RAIZ), "archive", commit, "src"], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", td], input=tar, check=True)
        codigo = (
            "import json,sys\nfrom pathlib import Path\nsys.path.insert(0, '.')\n"
            "from src.segmentacion_jerarquica.parser import construir_arbol\n"
            "import hashlib\nout={}\n"
            f"for d in {documentos!r}:\n"
            f"    t=Path({str(dir_textos)!r})/(d+'.txt')\n"
            "    a=construir_arbol(t.read_text(encoding='utf-8'), d)\n"
            "    out[d]={n.id:{'ruta':n.ruta,'texto':hashlib.sha256(n.texto.encode('utf-8')).hexdigest()[:16],'nivel':n.nivel} for n in a.recorrer() if n.nivel!='norma'}\n"
            "print(json.dumps(out))\n")
        r = subprocess.run([sys.executable, "-c", codigo], cwd=td, capture_output=True, text=True, check=True, encoding="utf-8")
        return json.loads(r.stdout.strip().splitlines()[-1])


def leer_marcas(md_validada: str) -> dict[str, dict]:
    """id -> {marca, comentario, ruta, ini} de la validación de la autora (tolera el Markdown reescrito por un editor)."""
    out = {}
    for ln in desescapar_markdown(md_validada).splitlines():
        m = _RE_NODO.match(ln)
        if m:
            resto = m.group("resto")
            out[m.group("id")] = {"marca": m.group("m").lower(), "ruta": m.group("ruta").strip(),
                                  "comentario": resto.split("=>", 1)[1].strip() if "=>" in resto else ""}
    return out


def regenerar(doc_id: str, arbol: ArbolNorma, texto: str, md_validada: str, huellas_anteriores: dict[str, dict], *, patron_titulo: str | None = None,
              alcance: str = "completo", reglas: str = "") -> tuple[str, dict]:
    marcas = leer_marcas(md_validada)
    nodos = nodos_en_alcance(arbol, patron_titulo)
    ids_nuevos = {n.id for n in nodos}
    lineas, cont = [], {"heredados_x": 0, "heredados_alerta": 0, "nuevos": 0, "modificados": 0}
    for n in nodos:
        ant = huellas_anteriores.get(n.id)
        marca = marcas.get(n.id)
        sangria = "  " * (len(n.ruta_jerarquica) - 1)
        titulo = f" «{n.titulo}»" if n.titulo else ""
        banderas = f" ⚑{','.join(n.banderas)}" if n.banderas else ""
        ini = " ".join(n.texto.split())[:90]
        base = f"{n.id}` {n.ruta}{titulo} · L{_linea_de(texto, n.char_start)} · «{ini}»{banderas}"
        igual = ant is not None and ant["ruta"] == n.ruta and ant["texto"] == huella(n.texto) and marca is not None
        if igual:
            if marca["marca"] == "x":
                cont["heredados_x"] += 1
                lineas.append(f"{sangria}- [x] `{base}")
            else:
                cont["heredados_alerta"] += 1
                lineas.append(f"{sangria}- [!] `{base} => {marca['comentario']}")
            continue
        if ant is None or marca is None:                       # no estaba en lo que la autora validó
            cont["nuevos"] += 1
            etiqueta = "⚑NUEVO"
        else:
            cont["modificados"] += 1
            motivos = [k for k, cambio in (("ruta", ant["ruta"] != n.ruta), ("texto", ant["texto"] != huella(n.texto))) if cambio]
            etiqueta = f"⚑MODIFICADO({'|'.join(motivos)})"
        antes = f" · antes: [{marca['marca']}] {marca['comentario']}".rstrip() if marca and marca["marca"] == "!" else ""
        lineas.append(f"{sangria}- [ ] `{base} {etiqueta}{antes}")
    eliminados = [(i, m) for i, m in marcas.items() if i not in ids_nuevos]
    cab = [f"# Borrador de referencia v2 — {doc_id}", "",
           f"- Alcance: {alcance}", f"- Texto limpio: `data/interim/textos/{doc_id}.txt` (L = número de línea de ese archivo)",
           f"- Parser: el de esta rama (numerales con prefijo del artículo, subnumerales, sección de las disposiciones){'; ' + reglas if reglas else ''}",
           f"- Nodos: {len(nodos)}. **Heredan tu marca (no hay que revisarlos): {cont['heredados_x'] + cont['heredados_alerta']}** "
           f"({cont['heredados_x']} `[x]`, {cont['heredados_alerta']} `[!]` alertas); **a revisar: {cont['nuevos'] + cont['modificados']}** "
           f"({cont['nuevos']} ⚑NUEVO, {cont['modificados']} ⚑MODIFICADO).", "",
           "## Cómo revisar", "",
           "Solo los nodos con `⚑NUEVO` o `⚑MODIFICADO(…)`: márcalos `[x]` o `[!] => comentario`. Los demás conservan tu marca de `_validada.md` (que no se modificó).",
           "**Revisa también dónde TERMINA cada nodo**, no solo dónde empieza: que no arrastre un encabezado, el párrafo de cierre del artículo ni el comienzo del nodo siguiente. "
           "Si el final es erróneo, marca `[!]` y escribe `=> final: sobra «el texto que sobra»`.", "",
           "## Árbol", ""]
    pie = ["", "## Nodos de tu validación que ya no existen en este borrador", ""]
    pie += [f"- `{i}` {m['ruta']} (marcado `[{m['marca']}]`{' => ' + m['comentario'] if m['comentario'] else ''})" for i, m in eliminados] or ["- (ninguno)"]
    pie += ["", "## Nodos que faltan", "", ""]
    cont["eliminados"] = len(eliminados)
    return "\n".join(cab + lineas + pie), cont


def main() -> None:
    from .parser import construir_arbol
    salida = RAIZ / "experiments" / "segmentacion" / "referencia"
    docs = {"tel-2df5d0ca10": (PATRON_LOT, "Titulo V + Titulo VI (aprox. 30 articulos)", ""),
            "tel-8eae6f5a69": (None, "completo", ""),
            "tel-29d1083b9a": (None, "completo", "con la regla de citas (por defecto)")}
    antes = arboles_del_parser_validado(list(docs))
    resumen = {}
    for d, (patron, alcance, reglas) in docs.items():
        texto = (RAIZ / "data" / "interim" / "textos" / f"{d}.txt").read_text(encoding="utf-8")
        arbol = construir_arbol(texto, d)
        md = (salida / f"{d}_validada.md").read_text(encoding="utf-8")
        nuevo, cont = regenerar(d, arbol, texto, md, antes[d], patron_titulo=patron, alcance=alcance, reglas=reglas)
        (salida / f"{d}_borrador_v2.md").write_text(nuevo, encoding="utf-8")
        resumen[d] = cont
        print(d, cont)
    (salida / "_resumen_borradores_v2.json").write_text(json.dumps(resumen, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()


def generar_borrador_lexis(doc_id: str = "gen-dba0aa2971", articulos: tuple[str, str] = ("1", "19")) -> Path:
    """Borrador de la referencia de CONTRASTE en formato Lexis (un tramo de unos 20 artículos de la Ley Orgánica de Defensa del Consumidor).

    Se genera SIN mirar sus nodos y no se usa para diseñar ni ajustar ninguna regla: el parser queda congelado en el commit que se anota en el encabezado, y cualquier cambio posterior
    del parser deja de ser comparable con esta referencia. El tramo (artículos 1 a 19, con el 6.1: 20 artículos) se eligió solo por conteos de nodos hijos."""
    from .parser import construir_arbol
    from .referencia import borrador_markdown
    texto = (RAIZ / "data" / "interim" / "textos" / f"{doc_id}.txt").read_text(encoding="utf-8")
    arbol = construir_arbol(texto, doc_id)
    commit = subprocess.run(["git", "-C", str(RAIZ), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    md = borrador_markdown(arbol, texto, ruta_texto=f"data/interim/textos/{doc_id}.txt", alcance=f"artículos {articulos[0]} a {articulos[1]} (20 artículos, con el 6.1)", articulos=articulos,
                           notas=[f"**Referencia de contraste en formato Lexis: NO se usa para diseñar ni ajustar reglas.** Parser congelado en el commit `{commit}`.",
                                  "Convenciones de los comentarios `[!]`: `=> pertenece a: Art. 5 > 2` (padre correcto), `=> falso` (el nodo no existe), `=> alerta de texto` (corte correcto, faltan palabras), "
                                  "`=> final: sobra «texto»` (el nodo termina mal)."])
    salida = RAIZ / "experiments" / "segmentacion" / "referencia" / f"{doc_id}_borrador_lexis.md"
    salida.write_text(md, encoding="utf-8")
    return salida
