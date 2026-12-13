"""Evaluación de extractores (actual y Docling) contra las referencias validadas por la autora: `cut_accuracy` y `text_integrity`, por documento y en total.

Dos grupos de referencias, que se reportan por separado:
  - de DISEÑO (LOT Títulos V y VI, reglamento, Código de Ética): las reglas del parser se diseñaron con estos documentos, así que sus cifras son optimistas;
  - de CONTRASTE en formato Lexis (`gen-dba0aa2971`, un tramo de unos 20 artículos de la Ley Orgánica de Defensa del Consumidor): NO se usó para diseñar ni ajustar ninguna regla.

La referencia son SUS marcas (`experiments/segmentacion/referencia/<doc>_validada.md`), que no se modifican. De cada archivo se toman:
  - los nodos `[x]` y las alertas de texto (corte y padre correctos);
  - los nodos `[!]` con padre equivocado, en su ubicación correcta;
  - los nodos `[!]` que no existen (falsos) quedan fuera de la referencia;
  - los «Nodos que faltan», con su ruta.
Para los tres documentos de diseño la lectura de cada comentario está en `CORRECCIONES`; para una referencia nueva se leen de convenciones en el comentario del `[!]`:
`=> pertenece a: Art. 5 > 2` (padre correcto), `=> falso` (el nodo no existe), `=> alerta de texto` (corte correcto, faltan palabras), `=> final: sobra «texto»` (el nodo termina mal: arrastra ese texto).

Emparejamiento (el mismo para cualquier extractor, también para Docling, cuyos ids de artículo pueden diferir): dentro de cada artículo raíz, un nodo del extractor corresponde a uno
de la referencia si su texto EMPIEZA igual (las 3 primeras palabras, sin puntuación ni mayúsculas; si el texto perdió palabras al inicio, por similitud del comienzo dentro del mismo
artículo y nivel); los duplicados (p. ej. 7.8 y 7.10) se emparejan en orden natural. Se separan cuatro cosas:
  - corte de inicio: ¿existe un nodo que empiece donde empieza el de la referencia?
  - corte de FINAL: entre los emparejados, ¿el nodo termina donde debe? Un nodo cuyo final la autora marcó como erróneo (arrastra un encabezado, un párrafo de cierre del artículo o el
    comienzo del nodo siguiente) cuenta como error si el texto del extractor todavía arrastra ese tramo.  `cut_precision` y `cut_recall` exigen inicio Y final correctos
    (`cut_precision_inicio` y `cut_recall_inicio` son las versiones que miran solo el inicio);
  - nivel: entre los emparejados, ¿el nivel es el mismo?                             level_accuracy
  - padre: entre los emparejados, ¿cuelga del nodo emparejado con el padre de la referencia?   parent_accuracy
`text_integrity` (módulo `auditoria`): entre los nodos emparejados, proporción cuyo texto conserva todas las palabras del PDF (el texto de referencia del PDF, parseado con el
mismo parser y emparejado por el mismo método). Son métricas separadas; no se mezclan.
Alcance: la LOT (Títulos V y VI) y el tramo Lexis son referencias parciales (solo cuentan los nodos de sus artículos); en el reglamento y el Código de Ética (documento completo) cuentan
todos los nodos del extractor, de modo que un nodo falso (p. ej. el art-41 citado) baja la precisión. Las disposiciones cuentan como un solo grupo.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .modelo import ArbolNorma
from .parser import construir_arbol
from .referencia import desescapar_markdown, leer_checklist

RAIZ = Path(__file__).resolve().parents[2]
K_PALABRAS = 3
DOC_LEXIS = "gen-dba0aa2971"
# Referencias que cubren solo una parte del documento. En las demás (documento completo) cuentan TODOS los nodos del extractor.
ALCANCE_PARCIAL = {"tel-2df5d0ca10", DOC_LEXIS}
NIVEL_DE_SEGMENTO = {"art": "articulo", "disp": "articulo", "num": "numeral", "sub": "subnumeral", "lit": "literal"}

# Interpretación de los comentarios de la autora (ver cada archivo `_validada.md`). Rutas con el formato de `Nodo.ruta`.
CORRECCIONES = {
    "tel-2df5d0ca10": {   # «pertenece al numeral 2.1 … dentro del numeral 2»; arts. 37, 57 y 59: alerta de integridad de texto, el corte es correcto
        "alertas": {"art-37", "art-57", "art-59"},
        "reubicar": {"art-36/num-2/lit-a": "Art. 36 > 2 > 2.1 > a)", "art-36/num-2/lit-b": "Art. 36 > 2 > 2.1 > b)"}, "falsos": set()},
    "tel-8eae6f5a69": {   # «el literal depende del numeral 7.9, no directamente del artículo 7»
        "alertas": set(), "reubicar": {f"art-7/lit-{c}": f"Art. 7 > 7.9 > {c})" for c in "abcdefg"}, "falsos": set()},
    "tel-29d1083b9a": {   # «cita al Art. 41 de la Ley Orgánica de la Contraloría… no es artículo propio»; h) e i) pertenecen al Art. 18
        "alertas": set(), "reubicar": {"art-41/lit-h": "Art. 18 > h)", "art-41/lit-i": "Art. 18 > i)"}, "falsos": {"art-41"}},
}
# ERRORES DE FINAL (la autora, 2026-10-26): ruta del nodo de la referencia -> expresión del tramo que NO debe quedar en su texto.
#   Art. 36 (reglamento) y Art. 24 > h) (Código de Ética): arrastraban el encabezado «DISPOSICIONES GENERALES»;
#   Art. 21 > 4 (reglamento): «Los parámetros y metas…» es el párrafo de cierre del artículo, no del numeral 4;
#   Art. 7 > 7.9 > g) (reglamento): el 7.10 es independiente, no parte del literal g).
ERRORES_FINAL = {
    "tel-8eae6f5a69": {"Art. 36": r"DISPOSICIONES GENERALES", "Art. 21 > 4": r"Los parámetros y metas de calidad de los servicios iniciales",
                       "Art. 7 > 7.9 > g)": r"7\.10 La tasación"},
    "tel-29d1083b9a": {"Art. 24 > h)": r"DISPOSICIONES GENERALES"},
}
# Nodos que el BORRADOR (parser anterior) llevaba marcados `[x]` y cuyo final era erróneo según lo anterior (los `[!]` ya cuentan como error).
ERRORES_FINAL_BORRADOR = {"tel-8eae6f5a69": {"art-36"}, "tel-29d1083b9a": {"art-24/lit-h"}}
_RE_NODO = re.compile(r"^\s*-\s*\[(?P<m>[xX! ])\]\s+`(?P<id>[^`]+)`\s+(?P<ruta>.+?)\s+·\s+L(?P<l>\d+)\s+·\s+«(?P<ini>.*?)»(?P<resto>.*)$")
_RE_FALTA = re.compile(r"FALTA:\s*(?P<ruta>[^|]+)\|\s*(?P<ini>.*)$")


def palabras_norm(texto: str) -> list[str]:
    return re.findall(r"\w+", texto.lower())


def anclaje(texto: str) -> tuple[str, ...]:
    return tuple(palabras_norm(texto)[:K_PALABRAS])


def _raiz_de_ruta(ruta: str) -> str:
    m = re.match(r"^(Art\.\s*[\w\.]+)", ruta)
    return m.group(1).replace(" ", "") if m else "DISP"


def _clave_natural(ruta: str):
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", ruta) if t]


def _nivel_de_ruta(ruta: str, art: str) -> str:
    ultimo = ruta.split(" > ")[-1].strip()
    if ultimo.endswith(")"):
        return "literal"
    if "." in ultimo and re.match(r"^\d+(?:\.\d+)+$", ultimo):
        return "numeral" if ultimo.split(".")[0] == art and ultimo.count(".") == 1 else "subnumeral"
    return "numeral" if re.match(r"^\d+$", ultimo) else "articulo"


def correcciones_desde_comentarios(md: str) -> dict:
    """Convenciones de los comentarios `[!]` para una referencia nueva (ver el docstring del módulo): padre correcto, falso, alerta de texto y final erróneo."""
    c = {"alertas": set(), "reubicar": {}, "falsos": set(), "errores_final": {}}
    for ln in desescapar_markdown(md).splitlines():
        m = _RE_NODO.match(ln)
        if not m or m.group("m") != "!":
            continue
        corto = m.group("id").split("/", 1)[-1]
        com = m.group("resto").split("=>", 1)[1].strip() if "=>" in m.group("resto") else ""
        ruta = re.sub(r"\s+«.*?»", "", m.group("ruta").strip())
        if re.match(r"^falso\b", com, re.I):
            c["falsos"].add(corto)
        elif re.search(r"alerta de texto", com, re.I):
            c["alertas"].add(corto)
        elif (p := re.search(r"pertenece a:\s*(Art\..+?)\s*$", com)):
            c["reubicar"][corto] = p.group(1)
        elif (f := re.search(r"final:\s*sobra\s*«(.+?)»", com)):
            c["errores_final"][ruta] = re.escape(f.group(1))
    return c


def _correcciones(doc_id: str, md: str) -> dict:
    return CORRECCIONES.get(doc_id) or correcciones_desde_comentarios(md)


def errores_final_de(doc_id: str, md: str) -> dict[str, str]:
    return dict(ERRORES_FINAL.get(doc_id) or correcciones_desde_comentarios(md)["errores_final"])


def leer_referencia(doc_id: str, md: str) -> list[dict]:
    """Nodos de la referencia validada: dicts {ruta, nivel, raiz, padre_ruta, anclaje, origen}."""
    c = _correcciones(doc_id, md)
    md = desescapar_markdown(md)
    nodos: list[dict] = []
    en_faltan = False
    for ln in md.splitlines():
        if ln.strip().lstrip("*_ ").startswith("## Nodos que faltan"):
            en_faltan = True
            continue
        if en_faltan:
            m = _RE_FALTA.search(ln)
            if m:
                ruta = m.group("ruta").strip()
                art = re.match(r"Art\.\s*(\S+)", ruta).group(1)
                nodos.append({"ruta": ruta, "nivel": _nivel_de_ruta(ruta, art), "raiz": _raiz_de_ruta(ruta),
                              "padre_ruta": " > ".join(ruta.split(" > ")[:-1]) or None,
                              "anclaje": anclaje(m.group("ini").strip(" «»")), "inicio": tuple(palabras_norm(m.group("ini"))[:10]), "origen": "faltante"})
            continue
        m = _RE_NODO.match(ln)
        if not m or m.group("m") == " ":
            continue
        corto = m.group("id").split("/", 1)[-1]
        if corto in c["falsos"]:
            continue
        ruta = c["reubicar"].get(corto, re.sub(r"\s+«.*?»", "", m.group("ruta").strip()))      # sin el título del artículo
        nivel = NIVEL_DE_SEGMENTO[re.match(r"[a-z]+", corto.split("/")[-1]).group(0)]
        nodos.append({"ruta": ruta, "nivel": nivel, "raiz": _raiz_de_ruta(ruta) if nivel != "articulo" or ruta.startswith("Art.") else "DISP",
                      "padre_ruta": " > ".join(ruta.split(" > ")[:-1]) or None, "anclaje": anclaje(m.group("ini")),
                      "inicio": tuple(palabras_norm(m.group("ini"))[:10]),
                      "origen": "reubicado" if corto in c["reubicar"] else ("alerta" if corto in c["alertas"] else "correcto")})
    for n in nodos:
        if n["nivel"] == "articulo" and not n["ruta"].startswith("Art."):
            n["raiz"] = "DISP"
            n["padre_ruta"] = None                    # «Disposiciones generales > Primera»: la sección es una etiqueta de la ruta, no un nodo padre
    return nodos


def registros_de_arbol(arbol: ArbolNorma) -> list[dict]:
    """Nodos de un árbol del parser como registros comparables con la referencia."""
    out = []
    for n in arbol.recorrer():
        if n.nivel == "norma":
            continue
        raiz = "DISP" if n.tipo_unidad == "disposicion" else _raiz_de_ruta(n.ruta)
        texto = n.texto                                  # el borrador cita solo el texto propio (el título del artículo va aparte)
        out.append({"id": n.id, "parent_id": n.parent_id, "ruta": n.ruta, "nivel": n.nivel, "raiz": raiz, "texto": texto,
                    "anclaje": anclaje(texto), "inicio": tuple(palabras_norm(texto)[:25]), "palabras": Counter(palabras_norm(n.texto)),
                    "raiz_id": arbol.raiz_id})
    return out


def emparejar(ref: list[dict], ext: list[dict], umbral: float = 0.6) -> dict[int, int]:
    """índice de `ref` -> índice de `ext`.
    Primera pasada, exacta: por (raíz, anclaje); los duplicados se emparejan en orden natural de ruta.
    Segunda pasada, tolerante: lo que queda sin pareja se une, dentro de la misma raíz y del mismo nivel, con el nodo en cuyo comienzo (primeras 25 palabras) aparecen, en orden,
    al menos `umbral` de las palabras de arranque de la referencia (primeras 10). Hace falta porque un texto con palabras perdidas al comienzo («Telecomunicaciones podrá…» por «La Agencia de… las Telecomunicaciones podrá…»)
    no coincide en las 3 primeras palabras con el texto completo, y no debe contarse como un corte distinto."""
    from difflib import SequenceMatcher
    por_ref, por_ext = defaultdict(list), defaultdict(list)
    for i, r in enumerate(ref):
        por_ref[(r["raiz"], r["anclaje"])].append(i)
    for j, e in enumerate(ext):
        por_ext[(e["raiz"], e["anclaje"])].append(j)
    pares = {}
    for k, lr in por_ref.items():
        le = por_ext.get(k, [])
        lr = sorted(lr, key=lambda i: _clave_natural(ref[i]["ruta"]))
        le = sorted(le, key=lambda j: _clave_natural(ext[j]["ruta"]))
        for i, j in zip(lr, le):
            pares[i] = j
    libres_ext = defaultdict(list)
    usados = set(pares.values())
    for j, e in enumerate(ext):
        if j not in usados:
            libres_ext[(e["raiz"], e["nivel"])].append(j)
    for i, r in enumerate(ref):
        if i in pares:
            continue
        mejor, mejor_s = None, umbral
        for j in libres_ext.get((r["raiz"], r["nivel"]), []):
            if j in usados:
                continue
            sm = SequenceMatcher(None, list(r["inicio"]), list(ext[j]["inicio"]), autojunk=False)
            sim = sum(b.size for b in sm.get_matching_blocks()) / max(len(r["inicio"]), 1)      # fracción de las palabras de arranque de la referencia que aparecen, en orden, en el extractor
            if sim >= mejor_s:
                mejor, mejor_s = j, sim
        if mejor is not None:
            pares[i] = mejor
            usados.add(mejor)
    return pares


def cut_accuracy(ref: list[dict], ext: list[dict], alcance_parcial: bool = False, errores_final: dict[str, str] | None = None) -> dict:
    raices = {r["raiz"] for r in ref}
    en_alcance = [e for e in ext if e["raiz"] in raices] if alcance_parcial else list(ext)
    pares = emparejar(ref, en_alcance)
    id_a_ref = {en_alcance[j]["id"]: ref[i]["ruta"] for i, j in pares.items()}
    nivel_ok = padre_ok = 0
    con_final_erroneo = []
    for i, j in pares.items():
        e, r = en_alcance[j], ref[i]
        nivel_ok += e["nivel"] == r["nivel"]
        if r["padre_ruta"] is None:
            padre_ok += e["parent_id"] == e["raiz_id"]
        else:
            padre_ok += id_a_ref.get(e["parent_id"]) == r["padre_ruta"]
        patron = (errores_final or {}).get(r["ruta"])
        if patron and re.search(patron, e["texto"]):
            con_final_erroneo.append(r["ruta"])
    tp, n_ext, n_ref, ef = len(pares), len(en_alcance), len(ref), len(con_final_erroneo)
    pi, ri = (tp / n_ext if n_ext else 0.0), (tp / n_ref if n_ref else 0.0)                      # solo el inicio
    p, rc = ((tp - ef) / n_ext if n_ext else 0.0), ((tp - ef) / n_ref if n_ref else 0.0)         # inicio Y final
    return {"n_referencia": n_ref, "n_extractor": n_ext, "emparejados": tp, "errores_de_final": ef,
            "cut_precision": p, "cut_recall": rc, "cut_f1": (2 * p * rc / (p + rc)) if (p + rc) else 0.0,
            "cut_precision_inicio": pi, "cut_recall_inicio": ri,
            "level_accuracy": nivel_ok / tp if tp else None, "parent_accuracy": padre_ok / tp if tp else None,
            "nodos_con_final_erroneo": sorted(con_final_erroneo),
            "sin_emparejar_ref": sorted(ref[i]["ruta"] for i in set(range(n_ref)) - set(pares))[:12],
            "sin_emparejar_ext": sorted(en_alcance[j]["ruta"] for j in set(range(n_ext)) - set(pares.values()))[:12]}


def text_integrity(ref: list[dict], ext: list[dict], ref_texto: list[dict], alcance_parcial: bool = False) -> dict:
    """Entre los nodos del extractor emparejados con la referencia, proporción cuyo texto conserva todas las palabras del PDF."""
    raices = {r["raiz"] for r in ref}
    en_alcance = [e for e in ext if e["raiz"] in raices] if alcance_parcial else list(ext)
    pares = emparejar(ref, en_alcance)
    # palabras del PDF por nodo de la referencia: nodo del árbol de texto de referencia con el mismo comienzo
    pdf_nodos = [t for t in ref_texto if t["raiz"] in raices] if alcance_parcial else list(ref_texto)
    pares_pdf = emparejar(ref, pdf_nodos)
    evaluados = perdidos = palabras_perdidas = 0
    detalle = []
    for i, j in pares.items():
        if i not in pares_pdf:
            continue
        pdf = pdf_nodos[pares_pdf[i]]["palabras"]
        if not sum(pdf.values()):
            continue
        evaluados += 1
        faltan = pdf - en_alcance[j]["palabras"]
        if faltan:
            perdidos += 1
            palabras_perdidas += sum(faltan.values())
            detalle.append(ref[i]["ruta"])
    return {"nodos_evaluados": evaluados, "nodos_con_perdida": perdidos, "palabras_perdidas": palabras_perdidas,
            "text_integrity": (1 - perdidos / evaluados) if evaluados else None, "nodos_con_perdida_rutas": detalle[:40]}


def evaluar_documento(doc_id: str, md_validada: str, extractores: dict[str, ArbolNorma], arbol_texto_referencia: ArbolNorma) -> dict:
    ref = leer_referencia(doc_id, md_validada)
    ref_texto = registros_de_arbol(arbol_texto_referencia)
    fin = errores_final_de(doc_id, md_validada)
    parcial = doc_id in ALCANCE_PARCIAL
    out = {"n_referencia": len(ref), "extractores": {}}
    for nombre, arbol in extractores.items():
        ext = registros_de_arbol(arbol)
        out["extractores"][nombre] = {"cut": cut_accuracy(ref, ext, parcial, fin), "text": text_integrity(ref, ext, ref_texto, parcial)}
    return out


def total(por_doc: dict[str, dict], extractor: str) -> dict:
    """Total sobre los documentos, sumando conteos (no promediando razones)."""
    cut = Counter()
    txt = Counter()
    niv = pad = 0
    for d in por_doc.values():
        c = d["extractores"][extractor]["cut"]
        t = d["extractores"][extractor]["text"]
        cut.update({"n_referencia": c["n_referencia"], "n_extractor": c["n_extractor"], "emparejados": c["emparejados"], "errores_de_final": c["errores_de_final"]})
        niv += round((c["level_accuracy"] or 0) * c["emparejados"])
        pad += round((c["parent_accuracy"] or 0) * c["emparejados"])
        txt.update({"nodos_evaluados": t["nodos_evaluados"], "nodos_con_perdida": t["nodos_con_perdida"], "palabras_perdidas": t["palabras_perdidas"]})
    tp, ef = cut["emparejados"], cut["errores_de_final"]
    p, r = (tp - ef) / cut["n_extractor"], (tp - ef) / cut["n_referencia"]
    return {"cut": {**cut, "cut_precision": p, "cut_recall": r, "cut_f1": 2 * p * r / (p + r) if p + r else 0.0,
                    "cut_precision_inicio": tp / cut["n_extractor"], "cut_recall_inicio": tp / cut["n_referencia"],
                    "level_accuracy": niv / tp, "parent_accuracy": pad / tp},
            "text": {**txt, "text_integrity": 1 - txt["nodos_con_perdida"] / txt["nodos_evaluados"]}}


def borrador_con_marcas(doc_id: str, md: str) -> dict:
    """Métricas del BORRADOR (el parser anterior a esta rama) según las marcas de la autora, con la misma separación de alertas, falsos, errores de padre, de corte y de final."""
    from .metricas import cut_accuracy_validada
    c = _correcciones(doc_id, md)
    return cut_accuracy_validada(md, alertas_de_texto=c["alertas"], errores_de_final=ERRORES_FINAL_BORRADOR.get(doc_id, set()))


def total_borrador(por_doc: dict[str, dict]) -> dict:
    n = sum(m["n_propuestos"] for m in por_doc.values())
    buenos = sum(m["n_correctos"] + m["alertas_de_texto"] for m in por_doc.values())
    ref = sum(m["n_referencia"] for m in por_doc.values())
    con_corte = sum(m["n_propuestos"] - m["nodos_falsos"] - m["errores_de_corte"] for m in por_doc.values())
    return {"n_propuestos": n, "n_referencia": ref, "cut_precision": buenos / n, "cut_recall": buenos / ref,
            "boundary_precision": con_corte / n, "parent_accuracy": buenos / con_corte}


def _f(x) -> str:
    return "—" if x is None else f"{x:.3f}".replace(".", ",")


NOMBRES = {"tel-2df5d0ca10": "LOT (Títulos V y VI)", "tel-8eae6f5a69": "Reglamento", "tel-29d1083b9a": "Código de Ética",
           DOC_LEXIS: "Ley de Defensa del Consumidor (tramo Lexis)", "TOTAL": "**Total**"}


def tablas_markdown(resultado: dict) -> str:
    """Tablas de `cut_accuracy` y `text_integrity` por documento y en total, una fila por extractor (más el borrador con las marcas de la autora si está)."""
    docs = [d for d in resultado if d not in ("TOTAL", "_borrador")]
    extractores = list(resultado[docs[0]]["extractores"])
    b = resultado.get("_borrador", {})
    out = ["**cut_accuracy** (corte = dónde empieza y dónde termina cada nodo; precisión y exhaustividad de cortes exigen inicio y final correctos; `inicio` mira solo el comienzo)", "",
           "| Documento | Extractor | cut_precision | cut_recall | cut_f1 | precisión / exhaustividad solo de inicio | errores de final | level_accuracy | parent_accuracy | nodos (extractor / referencia) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for d in [*docs, "TOTAL"] if len(docs) > 1 else docs:
        if d in b:
            m = b[d]
            out.append(f"| {NOMBRES[d]} | borrador (parser anterior, con tus marcas) | {_f(m['cut_precision'])} | {_f(m['cut_recall'])} | — | — | — | — | {_f(m['parent_accuracy'])} | {m['n_propuestos']} / {m['n_referencia']} |")
        for e in extractores:
            c = resultado[d]["extractores"][e]["cut"]
            out.append(f"| {NOMBRES[d]} | {e} | {_f(c['cut_precision'])} | {_f(c['cut_recall'])} | {_f(c['cut_f1'])} | {_f(c['cut_precision_inicio'])} / {_f(c['cut_recall_inicio'])} | {c['errores_de_final']} "
                       f"| {_f(c['level_accuracy'])} | {_f(c['parent_accuracy'])} | {c['n_extractor']} / {c['n_referencia']} |")
    out += ["", "**text_integrity** (proporción de nodos cuyo texto conserva todas las palabras del PDF)", "",
            "| Documento | Extractor | text_integrity | nodos con pérdida / evaluados | palabras perdidas |", "|---|---|---|---|---|"]
    for d in [*docs, "TOTAL"] if len(docs) > 1 else docs:
        for e in extractores:
            t = resultado[d]["extractores"][e]["text"]
            out.append(f"| {NOMBRES[d]} | {e} | {_f(t['text_integrity'])} | {t['nodos_con_perdida']} / {t['nodos_evaluados']} | {t['palabras_perdidas']} |")
    return "\n".join(out)


def _evaluar_doc(doc_id: str, inv, md: str, v2: bool) -> dict:
    import gzip

    from . import auditoria as A
    with gzip.open(RAIZ / "data" / "interim" / "cache_extraccion" / f"{inv.loc[doc_id, 'sha256']}.json.gz", "rt", encoding="utf-8") as fh:
        paginas = json.load(fh)["paginas"]
    actual = (RAIZ / "data" / "interim" / "textos" / f"{doc_id}.txt").read_text(encoding="utf-8")
    docling = (RAIZ / "experiments" / "docling" / "salida" / "textos" / f"{doc_id}.txt").read_text(encoding="utf-8")
    ref_texto, _ = A.texto_referencia_marcado(paginas)
    arbol_ref = construir_arbol(ref_texto.replace(A.MARCA, ""), doc_id)
    extractores = {"actual (corpus v1)": construir_arbol(actual, doc_id),
                   "actual (v1, sin regla de citas)": construir_arbol(actual, doc_id, distinguir_citas=False)}
    ruta_v2 = RAIZ / "data" / "interim_v2" / "textos" / f"{doc_id}.txt"
    if v2 and ruta_v2.exists():
        extractores["actual (corpus v2, limpieza corregida)"] = construir_arbol(ruta_v2.read_text(encoding="utf-8"), doc_id)
    extractores["Docling"] = construir_arbol(docling, doc_id)
    return evaluar_documento(doc_id, md, extractores, arbol_ref)


def evaluar_todo(inv) -> dict:
    """Referencias de diseño (tres documentos) y, si ya está validada, la referencia Lexis (no vista)."""
    ref_dir = RAIZ / "experiments" / "segmentacion" / "referencia"
    diseno = {d: _evaluar_doc(d, inv, (ref_dir / f"{d}_validada.md").read_text(encoding="utf-8"), True) for d in CORRECCIONES}
    diseno["_borrador"] = {d: borrador_con_marcas(d, (ref_dir / f"{d}_validada.md").read_text(encoding="utf-8")) for d in CORRECCIONES}
    diseno["_borrador"]["TOTAL"] = total_borrador(diseno["_borrador"])
    diseno["TOTAL"] = {"extractores": {n: total({k: v for k, v in diseno.items() if k not in ("TOTAL", "_borrador")}, n)
                                       for n in diseno[next(iter(CORRECCIONES))]["extractores"]}}
    resultado = dict(diseno)
    ruta = ref_dir / f"{DOC_LEXIS}_validada.md"
    resultado["_lexis"] = ({"estado": "validada", "resultado": {DOC_LEXIS: _evaluar_doc(DOC_LEXIS, inv, ruta.read_text(encoding="utf-8"), True)}} if ruta.exists()
                           else {"estado": "pendiente de validación: falta experiments/segmentacion/referencia/gen-dba0aa2971_validada.md"})
    return resultado


def main() -> None:
    import argparse

    import pandas as pd

    from ..guard import autorizar_test
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--salida", type=Path, default=RAIZ / "experiments" / "segmentacion" / "auditoria" / "metricas_ot1.json")
    a = ap.parse_args()
    autorizar_test("cache_extraccion y textos de los documentos de referencia (train/aux_train): metricas de OE1", "fase1_inventario")
    inv = pd.read_parquet(RAIZ / "data" / "interim" / "inventario_docs.parquet").drop_duplicates("doc_id").set_index("doc_id")
    for d in (*CORRECCIONES, DOC_LEXIS):
        assert inv.loc[d, "split"] in ("train", "val", "aux_train"), "la referencia solo usa documentos de desarrollo"
    resultado = evaluar_todo(inv)
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    a.salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=1, default=list), encoding="utf-8")
    bloques = [("DISEÑO", {k: v for k, v in resultado.items() if not k.startswith("_") or k == "_borrador"})]
    if resultado["_lexis"].get("estado") == "validada":
        bloques.append(("LEXIS (no vista)", resultado["_lexis"]["resultado"]))
    else:
        print("LEXIS:", resultado["_lexis"]["estado"])
    for titulo, bloque in bloques:
        print("#####", titulo)
        for doc, d in bloque.items():
            if doc == "_borrador":
                continue
            print("==", doc)
            for n, m in d["extractores"].items():
                c, t = m["cut"], m["text"]
                print(f"  {n:<42} cut P={c['cut_precision']:.3f} R={c['cut_recall']:.3f} (inicio P={c['cut_precision_inicio']:.3f} R={c['cut_recall_inicio']:.3f}; errores de final {c['errores_de_final']})"
                      f" nivel={c['level_accuracy']:.3f} padre={c['parent_accuracy']:.3f} | text_integrity={t['text_integrity']:.3f} ({t['nodos_con_perdida']}/{t['nodos_evaluados']})")


if __name__ == "__main__":
    main()
