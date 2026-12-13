"""Análisis de la lectura de errores de la investigadora (2026-11-22): cuántos errores hay por causa y por brazo, qué proporción tiene el gold discutible, cuántos son compartidos frente a exclusivos y cómo se compara el perfil
de causas de los LLM (R-gpt y F-claude) con el de E-robertalex. SOLO CIFRAS AGREGADAS: no se usa ni se imprime ninguna columna de texto del archivo (`texto`, `justificacion`, `nota`).

Propósito `analisis_post_eval` (solo etiquetas, una línea en el log de acceso real). Lee `errores_lectura.csv` (privado, fuera del repo) y verifica su estructura SIN mirar el texto: cabecera exacta, 18 columnas por fila y que las filas
(frag_id, brazo, tipo_error, compartido) son exactamente las que salen del gold y de las predicciones guardadas (con el mismo sorteo de semilla 42 para E-robertalex). Si Excel lo dejó en cp1252 o con «;», `normalizar` genera una copia
UTF-8 con BOM y coma sin cambiar ninguna celda (el original no se toca).

Reglas de lectura (decisión de la investigadora, 2026-11-22): una fila está LEÍDA si `muestra = sí`; las de `muestra = no` no se codifican y se reportan como NO LEÍDAS (no como «sin causa»). `gold_discutible` es sí / no / dudoso (la «G» de la primera lectura es «sí»).
La herramienta se niega a correr, ANTES de abrir el guardián, si alguna fila leída no tiene causa o no tiene un valor reconocido de gold_discutible: la lectura debe estar completa.
En los compartidos (el mismo error en R-gpt y F-claude) cada error aparece en dos filas; el perfil de causas de los LLM se calcula sobre errores ÚNICOS (la causa de R-gpt, y la de F-claude si R-gpt no la trae).

Uso:  python -m src.evaluacion.analisis_errores_causas --archivo errores_lectura.csv --gold-final G --predicciones CARPETA --salida DIR [--brazos R-gpt F-claude] [--brazo-muestra E-robertalex]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from .. import guard
from ..eval.metricas_aprobado import normalizar as normalizar_decision
from . import cierre_pendientes as cp
from . import errores_lectura as el
from . import evaluacion_final as ef

PROPOSITO = "analisis_post_eval"
USADAS = ("frag_id", "brazo", "tipo_error", "compartido", "muestra", "causa", "gold_discutible", "pred_es_obligacion", "pred_tipo", "pred_destinatario")
NOTA = ("Cifras agregadas de la lectura de errores de la investigadora (2026-11-22); sin texto. Los errores compartidos aparecen en dos filas (R-gpt y F-claude); el perfil de los LLM usa errores únicos. "
        "Descriptivo: con tan pocos errores no se hacen contrastes.")


class ArchivoInvalido(RuntimeError):
    pass


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def normalizar(origen: Path, destino: Path) -> dict:
    """Copia UTF-8 con BOM y coma de un CSV guardado en cp1252 y/o con «;», sin cambiar ninguna celda. Devuelve lo que detectó."""
    b = Path(origen).read_bytes()
    try:
        texto, codificacion = b.decode("utf-8-sig"), "utf-8"
    except UnicodeDecodeError:
        texto, codificacion = b.decode("cp1252"), "cp1252"
    cabecera = texto.split("\n", 1)[0]
    delim = ";" if cabecera.count(";") > cabecera.count(",") else ","
    filas = list(csv.reader(_lineas(texto), delimiter=delim))
    with open(destino, "w", encoding="utf-8-sig", newline="") as fh:
        csv.writer(fh, lineterminator="\r\n").writerows(filas)
    return {"codificacion_original": codificacion, "separador_original": delim, "filas": len(filas) - 1}


def _lineas(texto: str):
    import io
    return io.StringIO(texto, newline="")


def leer_codificacion(ruta: Path) -> list[dict]:
    """Filas del archivo con SOLO las columnas que se usan; el texto, la justificación y la nota se descartan al leer cada fila."""
    b = Path(ruta).read_bytes()
    try:
        t = b.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise ArchivoInvalido("el archivo no está en UTF-8: normalícelo con `normalizar` (copia sin cambiar celdas)") from e
    cabecera = t.split("\n", 1)[0].rstrip("\r")
    if cabecera.count(",") != len(el.CAMPOS) - 1 or cabecera.count(";"):
        raise ArchivoInvalido("el separador no es la coma o la cabecera no tiene las 18 columnas: normalícelo con `normalizar`")
    lector = csv.DictReader(_lineas(t), delimiter=",")
    if lector.fieldnames != el.CAMPOS:
        raise ArchivoInvalido("la cabecera no es la del archivo generado")
    filas = []
    for r in lector:
        if None in r or len(r) != len(el.CAMPOS):
            raise ArchivoInvalido("una fila no tiene 18 columnas")
        filas.append({k: (r[k] or "").strip() for k in USADAS})
    return filas


def filas_esperadas(gold: dict, docs: dict, pred: dict, brazos: list[str], brazo_muestra: str | None) -> set:
    """(frag_id, brazo, tipo_error, compartido) que debe tener el archivo según las etiquetas y las predicciones guardadas (misma regla y semilla que la herramienta que lo generó)."""
    errs = cp.errores(gold, docs, pred, list(brazos) + ([brazo_muestra] if brazo_muestra else []))
    claves = {b: {(f["frag_id"], el.CT[f["tipo_de_error"]]) for f in errs[b]} for b in brazos}
    comunes = set.intersection(*claves.values()) if len(brazos) > 1 else set()
    out = {(i, b, t, el.SI if (i, t) in comunes else el.NO) for b in brazos for (i, t) in claves[b]}
    if brazo_muestra:
        out |= {(f["frag_id"], brazo_muestra, el.CT[f["tipo_de_error"]], el.NO_APLICA) for f in el.muestra_del_brazo(errs[brazo_muestra])}
    return out


def verificar_estructura(filas: list[dict], esperadas: set) -> dict:
    obtenidas = [(f["frag_id"], f["brazo"], f["tipo_error"], f["compartido"]) for f in filas]
    s = set(obtenidas)
    return {"filas": len(filas), "sin_duplicados": len(s) == len(obtenidas), "coincide_con_las_etiquetas": s == esperadas, "faltan": len(esperadas - s), "sobran": len(s - esperadas)}


GD = {"g": "sí", "s": "sí", "si": "sí", "sí": "sí", "n": "no", "no": "no", "dudoso": "dudoso", "dud": "dudoso"}
VALORES_GD = ("sí", "no", "dudoso")
CAUSA_G = "G"          # código de la investigadora (2026-11-22): según su lectura, el sistema ACIERTA y el gold congelado no; va con gold_discutible = sí y conserva el tipo_error original


def valor_gd(v: str) -> str:
    """`gold_discutible` normalizado: sí / no / dudoso; la letra «G» de la primera lectura es «sí» (decisión de la investigadora); vacío = sin valor; otro texto = «?» (no reconocido)."""
    x = (v or "").strip().lower()
    return "" if not x else GD.get(x, "?")


def lectura_incompleta(filas: list[dict]) -> dict:
    """Estado de la lectura: una fila está LEÍDA si `muestra = sí`; las de `muestra = no` no se codifican y son NO LEÍDAS (no «sin causa»). La lectura está completa si toda fila leída tiene causa y un valor
    reconocido de gold_discutible."""
    leidas = [f for f in filas if f["muestra"] == el.SI]
    no_leidas = [f for f in filas if f["muestra"] != el.SI]
    sin_causa = sum(1 for f in leidas if not f["causa"])
    sin_valor = sum(1 for f in leidas if not valor_gd(f["gold_discutible"]))
    raros = sorted({f["gold_discutible"] for f in leidas if valor_gd(f["gold_discutible"]) == "?"})
    incoherentes = sorted((f["frag_id"], f["brazo"], f["tipo_error"], f["causa"]) for f in leidas if causa_incoherente(f))
    return {"filas": len(filas), "leidas": len(leidas), "no_leidas": len(no_leidas), "leidas_sin_causa": sin_causa, "leidas_sin_gold_discutible": sin_valor, "valores_de_gold_discutible_no_reconocidos": raros,
            "causas_incoherentes_con_el_tipo_de_error": incoherentes,
            "no_leidas_con_codificacion_ignorada": sum(1 for f in no_leidas if f["causa"] or f["gold_discutible"]), "completa": not (sin_causa or sin_valor or raros or incoherentes)}


def causa_incoherente(f: dict) -> bool:
    """La familia del código de causa (CT, FP o FN: sus dos primeras letras) debe coincidir con el `tipo_error` de la fila; la causa G (gold discutible) es la única que va con cualquier tipo.
    Se agregó en la segunda corrida (2026-11-23) tras una fila codificada FN1 con tipo_error CT."""
    c = (f.get("causa") or "").strip()
    return bool(c) and c != CAUSA_G and c[:2] != f.get("tipo_error")


def _n_evidencias(p) -> int:
    """Número de frases literales que cita el sistema como evidencia (longitud de la lista; una cadena no vacía cuenta como 1). Solo se usa el CONTEO: el contenido no se lee ni se imprime."""
    ev = p.get("evidencia") if isinstance(p, dict) else None
    if isinstance(ev, (list, tuple)):
        return len([x for x in ev if x])
    return 1 if ev else 0


def ct2_en_llm(filas: list[dict], gold: dict, pred: dict, brazos: list[str], codigo: str = "CT2") -> dict:
    """Criterio OBJETIVO y sin texto para las filas leídas del código `codigo` (CT2: confusión de tipo en disposiciones con varias conductas) de los LLM: en cuántas la salida del sistema cita más de una frase literal
    como evidencia (`evidencia` con 2 o más elementos), en cuántas registra más de un par (tipo, destinatario) y más de un tipo, y cuántos pares y tipos registra el gold en esas mismas filas. No se lee el contenido de la
    justificación (solo su longitud): el contenido es texto del fragmento y su lectura exigiría un propósito de texto del guardián."""
    filas_ct2 = [f for f in filas if f["causa"] == codigo and f["muestra"] == el.SI and f["brazo"] in brazos]
    out = {"criterio": ("evidencia con 2 o más frases literales citadas; 2 o más pares (tipo, destinatario) o 2 o más tipos en la salida; pares y tipos del gold en las mismas filas. "
                        "Conteos de estructura: no se lee ni se imprime ningún texto."), "filas": len(filas_ct2), "fragmentos_distintos": len({f["frag_id"] for f in filas_ct2}), "por_brazo": {}}
    tot = Counter()
    dist_gold, dist_pred = Counter(), Counter()
    for f in filas_ct2:
        p = pred[f["brazo"]].get(f["frag_id"])
        npred = normalizar_decision(p) if p is not None else None
        ng = normalizar_decision(gold[f["frag_id"]], gold=True)
        pares_p, tipos_p = (len(npred["pares"]), len(npred["tipos"])) if npred else (0, 0)
        c = {"evidencia_2_o_mas": int(_n_evidencias(p) >= 2), "pares_pred_2_o_mas": int(pares_p >= 2), "tipos_pred_2_o_mas": int(tipos_p >= 2),
             "pares_gold_2_o_mas": int(len(ng["pares"]) >= 2), "tipos_gold_2_o_mas": int(len(ng["tipos"]) >= 2), "gold_con_un_solo_par": int(len(ng["pares"]) == 1)}
        tot.update(c)
        out["por_brazo"].setdefault(f["brazo"], Counter()).update(c)
        out["por_brazo"][f["brazo"]]["filas"] += 1
        dist_gold[len(ng["pares"])] += 1
        dist_pred[pares_p] += 1
    out.update({k: tot.get(k, 0) for k in ("evidencia_2_o_mas", "pares_pred_2_o_mas", "tipos_pred_2_o_mas", "pares_gold_2_o_mas", "tipos_gold_2_o_mas", "gold_con_un_solo_par")})
    out["por_brazo"] = {b: dict(c) for b, c in out["por_brazo"].items()}
    out["pares_gold_distribucion"] = {str(k): v for k, v in sorted(dist_gold.items())}
    out["pares_pred_distribucion"] = {str(k): v for k, v in sorted(dist_pred.items())}
    return out


def totales_por_brazo(gold: dict, docs: dict, pred: dict, brazos: list[str]) -> dict:
    """Errores de cada brazo en TODO el conjunto de referencia (FP, FN, confusión de tipo y total), de las etiquetas y las predicciones guardadas (la misma regla de `cierre_pendientes.errores`)."""
    errs = cp.errores(gold, docs, pred, list(brazos))
    out = {}
    for b in brazos:
        c = Counter(el.CT[f["tipo_de_error"]] for f in errs[b])
        out[b] = {"FP": c.get("FP", 0), "FN": c.get("FN", 0), "CT": c.get("CT", 0), "total": len(errs[b]), "fragmentos_del_conjunto": len(gold)}
    return out

def _pct(a, b):
    return round(100 * a / b, 1) if b else None


def _gd(fs):
    c = Counter(valor_gd(f["gold_discutible"]) for f in fs)
    return {v: c.get(v, 0) for v in VALORES_GD}


def analizar(filas: list[dict], brazos: list[str], brazo_muestra: str | None, totales: dict | None = None, ct2: dict | None = None) -> dict:
    """Todo se calcula sobre las filas LEÍDAS (muestra = sí); las no leídas solo se cuentan. Un error compartido aparece en dos filas."""
    todos = list(brazos) + ([brazo_muestra] if brazo_muestra else [])
    llm = list(brazos)
    por = {b: [f for f in filas if f["brazo"] == b] for b in todos}
    leidas = {b: [f for f in por[b] if f["muestra"] == el.SI] for b in todos}
    codigos = sorted({f["causa"] for b in todos for f in leidas[b] if f["causa"]})
    out = {"nota": NOTA, "brazos": todos, "codigos": codigos, "lectura": lectura_incompleta(filas), "por_brazo": {}}
    for b in todos:
        fs, ls = por[b], leidas[b]
        con = [f for f in ls if f["causa"]]
        comp = [f for f in fs if f["compartido"] == el.SI]
        excl = [f for f in fs if f["compartido"] == el.NO]
        gd = _gd(ls)
        out["por_brazo"][b] = {
            "errores": len(fs), "leidas": len(ls), "no_leidas": len(fs) - len(ls), "con_causa": len(con), "sin_causa": len(ls) - len(con),
            "compartidos": len(comp), "exclusivos": len(excl), "compartidos_pct": _pct(len(comp), len(fs)) if b in llm else None,
            "tipo_de_error": dict(sorted(Counter(f["tipo_error"] for f in fs).items())),
            "causas": {c: sum(1 for f in con if f["causa"] == c) for c in codigos}, "causas_pct_de_las_leidas": {c: _pct(sum(1 for f in con if f["causa"] == c), len(con)) for c in codigos},
            "gold_discutible": gd, "gold_discutible_pct_de_las_leidas": {v: _pct(gd[v], len(ls)) for v in VALORES_GD},
            "leidas_compartidos": sum(1 for f in ls if f["compartido"] == el.SI), "leidas_exclusivos": sum(1 for f in ls if f["compartido"] == el.NO),
            "causas_compartidos": {c: sum(1 for f in con if f["causa"] == c and f["compartido"] == el.SI) for c in codigos},
            "causas_exclusivos": {c: sum(1 for f in con if f["causa"] == c and f["compartido"] == el.NO) for c in codigos},
            "causa_g": {"total": sum(1 for f in con if f["causa"] == CAUSA_G), "compartidos": sum(1 for f in con if f["causa"] == CAUSA_G and f["compartido"] == el.SI),
                        "exclusivos": sum(1 for f in con if f["causa"] == CAUSA_G and f["compartido"] == el.NO)},
        }
    # errores compartidos (R-gpt y F-claude): un error = dos filas (las dos leídas, por construcción de la muestra)
    por_id = {}
    for f in filas:
        if f["compartido"] == el.SI and f["muestra"] == el.SI:
            por_id.setdefault(f["frag_id"], {})[f["brazo"]] = f
    gd_comp = Counter(valor_gd(next(iter(d.values()))["gold_discutible"]) for d in por_id.values())
    out["compartidos"] = {"errores": len({f["frag_id"] for f in filas if f["compartido"] == el.SI}), "leidos": len(por_id), "gold_discutible": {v: gd_comp.get(v, 0) for v in VALORES_GD},
                          "gold_discutible_pct": {v: _pct(gd_comp.get(v, 0), len(por_id)) for v in VALORES_GD},
                          "con_la_misma_causa_en_los_dos_brazos": sum(1 for d in por_id.values() if len({f["causa"] for f in d.values()}) == 1),
                          "con_el_mismo_gold_discutible_en_los_dos_brazos": sum(1 for d in por_id.values() if len({valor_gd(f["gold_discutible"]) for f in d.values()}) == 1),
                          "causas": dict(sorted(Counter(next((f["causa"] for f in d.values() if f["causa"]), "") for d in por_id.values()).items()))}
    # perfil de causas: errores únicos LEÍDOS de los LLM (un compartido cuenta una vez) frente a los de E-robertalex
    unicos = {}
    for b in llm:
        for f in leidas[b]:
            k = (f["frag_id"], f["tipo_error"])
            if k not in unicos or (not unicos[k]["causa"] and f["causa"]):
                unicos[k] = f
    u_con = [f for f in unicos.values() if f["causa"]]
    gdu = _gd(unicos.values())
    perfil = {"llm_errores_unicos_leidos": len(unicos), "llm_con_causa": len(u_con), "llm_causas": {c: sum(1 for f in u_con if f["causa"] == c) for c in codigos},
              "llm_causas_pct": {c: _pct(sum(1 for f in u_con if f["causa"] == c), len(u_con)) for c in codigos},
              "llm_gold_discutible": gdu, "llm_gold_discutible_pct": {v: _pct(gdu[v], len(unicos)) for v in VALORES_GD}}
    u_sin_g = [f for f in u_con if f["causa"] != CAUSA_G]
    perfil.update({"llm_causa_g": len(u_con) - len(u_sin_g), "llm_n_sin_g": len(u_sin_g), "llm_causas_sin_g": {c: sum(1 for f in u_sin_g if f["causa"] == c) for c in codigos if c != CAUSA_G},
                   "llm_causas_sin_g_pct": {c: _pct(sum(1 for f in u_sin_g if f["causa"] == c), len(u_sin_g)) for c in codigos if c != CAUSA_G}})
    if brazo_muestra:
        e = out["por_brazo"][brazo_muestra]
        ids_llm = {f["frag_id"] for b in llm for f in por[b]}
        perfil.update({"e_errores_leidos": e["leidas"], "e_con_causa": e["con_causa"], "e_causas": e["causas"], "e_causas_pct": e["causas_pct_de_las_leidas"],
                       "e_gold_discutible": e["gold_discutible"], "e_gold_discutible_pct": e["gold_discutible_pct_de_las_leidas"],
                       "e_errores_que_tambien_son_error_de_un_llm": sum(1 for f in por[brazo_muestra] if f["frag_id"] in ids_llm),
                       "e_causa_g": e["causa_g"]["total"], "e_n_sin_g": e["con_causa"] - e["causa_g"]["total"],
                       "e_causas_sin_g": {c: e["causas"][c] for c in codigos if c != CAUSA_G},
                       "e_causas_sin_g_pct": {c: _pct(e["causas"][c], e["con_causa"] - e["causa_g"]["total"]) for c in codigos if c != CAUSA_G},
                       "comparable": e["con_causa"] >= 10 and len(u_con) >= 10,
                       "aviso": "E-robertalex tiene menos de 10 filas con causa asignada: el perfil se informa, pero no es comparable con el de los LLM." if e["con_causa"] < 10 else ""})
    out["perfil"] = perfil
    leidas_todas = [f for b in todos for f in leidas[b]]
    out["distintos"] = {"revisiones": len(leidas_todas), "errores_distintos": len({(f["frag_id"], f["tipo_error"]) for f in leidas_todas}),
                        "causa_g_revisiones": sum(1 for f in leidas_todas if f["causa"] == CAUSA_G), "causa_g_fragmentos_distintos": len({f["frag_id"] for f in leidas_todas if f["causa"] == CAUSA_G}),
                        "nota": "Una revisión es un error de un sistema: un error compartido por R-gpt y F-claude se revisó para los dos sistemas (dos revisiones). Error distinto = par (fragmento, tipo de error)."}
    if totales is not None:
        out["cruzada"] = {"nota": "Los conteos por causa son de la muestra LEÍDA (todos los compartidos, una muestra de los exclusivos de cada LLM y 10 de E-robertalex) y NO son tasas comparables entre sistemas.",
                          "por_brazo": {b: {"errores_en_el_conjunto": totales[b], "revisiones_leidas": out["por_brazo"][b]["leidas"], "causas_en_las_leidas": out["por_brazo"][b]["causas"]} for b in todos}}
    if ct2 is not None:
        out["ct2_llm"] = ct2
    # identificadores (frag_id, brazo, tipo de error, compartido, gold discutible) de las filas leídas por causa: SOLO identificadores y etiquetas, nunca texto; van a un anexo de la tesis, no al paper
    out["identificadores"] = {c: sorted(({"frag_id": f["frag_id"], "brazo": f["brazo"], "tipo_error": f["tipo_error"], "compartido": f["compartido"], "gold_discutible": valor_gd(f["gold_discutible"])}
                                         for b in todos for f in leidas[b] if f["causa"] == c), key=lambda d: (d["frag_id"], d["brazo"])) for c in codigos}
    return out


def composicion(filas: list[dict], brazos: list[str], brazo_muestra: str | None) -> dict:
    """Composición de los errores distintos (clave = frag_id + tipo_error) de las filas LEÍDAS: en cuántos sistemas aparece cada clave y en qué combinación, y si los sistemas que la comparten dieron la MISMA
    predicción (es_obligacion, tipo, destinatario). «Compartido» del archivo significa solo la misma clave en R-gpt y F-claude; esta función separa «mismo error» (misma predicción) de «misma clave».
    Solo usa la hoja de lectura (identificadores y etiquetas de predicción): no abre el guardián, no lee texto ni gold."""
    por_clave: dict = {}
    for f in filas:
        if f["muestra"] == el.SI:
            por_clave.setdefault((f["frag_id"], f["tipo_error"]), {})[f["brazo"]] = (f["pred_es_obligacion"], f["pred_tipo"], f["pred_destinatario"])
    n_sistemas, combinaciones = {}, {}
    for k, v in por_clave.items():
        n_sistemas[str(len(v))] = n_sistemas.get(str(len(v)), 0) + 1
        c = " + ".join(sorted(v))
        combinaciones[c] = combinaciones.get(c, 0) + 1
    out = {"claves": len(por_clave), "claves_por_numero_de_sistemas": dict(sorted(n_sistemas.items())), "claves_por_combinacion": dict(sorted(combinaciones.items()))}
    if len(brazos) == 2:
        a, b = brazos
        ambas = [v for v in por_clave.values() if a in v and b in v]
        iguales = sum(1 for v in ambas if v[a] == v[b])
        out["llm_claves_compartidas"] = len(ambas)
        out["llm_compartidas_misma_prediccion"] = iguales
        out["llm_compartidas_distinta_prediccion"] = len(ambas) - iguales
        if brazo_muestra:
            pares = [(v[brazo_muestra], v[x]) for v in por_clave.values() if brazo_muestra in v for x in brazos if x in v]
            out["e_claves_comunes_con_un_llm"] = len({k for k, v in por_clave.items() if brazo_muestra in v and any(x in v for x in brazos)})
            out["e_comparaciones_con_un_llm"] = len(pares)
            out["e_comparaciones_misma_prediccion"] = sum(1 for p, q in pares if p == q)
    return out


def agregar_composicion(archivo: Path, salida: Path, brazos: list[str], brazo_muestra: str | None = "E-robertalex") -> dict:
    """Agrega `composicion` a un analisis_errores.json ya generado (sin abrir el guardián): exige que el SHA-256 de la hoja de lectura sea el que dejó la corrida y reescribe el MANIFEST."""
    salida = Path(salida)
    ruta = salida / "analisis_errores.json"
    res = json.loads(ruta.read_text(encoding="utf-8"))
    if res.get("archivo_fuente_sha256") != _sha(Path(archivo).read_bytes()):
        raise ArchivoInvalido("la hoja de lectura no es la de la corrida del análisis (SHA-256 distinto)")
    filas = leer_codificacion(archivo)
    if not lectura_incompleta(filas)["completa"]:
        raise ArchivoInvalido("la lectura está incompleta")
    res["composicion"] = composicion(filas, brazos, brazo_muestra)
    ruta.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    man = {n: _sha((salida / n).read_bytes()) for n in ("analisis_errores.json", "errores_por_causa_y_brazo.csv")}
    (salida / "MANIFEST_analisis_errores.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return res["composicion"]


def escribir(res: dict, estructura: dict, salida: Path, fuente: Path) -> dict:
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    res = {**res, "estructura_del_archivo": estructura, "archivo_fuente_sha256": _sha(Path(fuente).read_bytes())}
    (salida / "analisis_errores.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(salida / "errores_por_causa_y_brazo.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["causa"] + [f"{b}_n" for b in res["brazos"]] + ["compartidos_errores", "llm_errores_unicos"])
        for c in res["codigos"]:
            w.writerow([c] + [res["por_brazo"][b]["causas"][c] for b in res["brazos"]] + [res["compartidos"]["causas"].get(c, 0), res["perfil"]["llm_causas"][c]])
    man = {n: _sha((salida / n).read_bytes()) for n in ("analisis_errores.json", "errores_por_causa_y_brazo.csv")}
    (salida / "MANIFEST_analisis_errores.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


def correr(archivo: Path, gold_final: Path, predicciones: Path, salida: Path, brazos: list[str], brazo_muestra: str | None = "E-robertalex") -> dict:
    el._fuera_del_repo(Path(archivo).parent)
    filas = leer_codificacion(archivo)
    lectura = lectura_incompleta(filas)
    if not lectura["completa"]:
        raise ArchivoInvalido("la lectura está incompleta (se niega ANTES de abrir el guardián, sin dejar línea en el log): " + json.dumps({k: v for k, v in lectura.items() if k != "completa"}, ensure_ascii=False))
    guard.autorizar_test("análisis de la lectura de errores de la investigadora: etiquetas del gold congelado y predicciones guardadas; cifras agregadas, sin texto", PROPOSITO, gold=True)
    gold, docs = ef._leer_gold(gold_final)
    pred, _ = ef._leer_predicciones(predicciones)
    estructura = verificar_estructura(filas, filas_esperadas(gold, docs, pred, brazos, brazo_muestra))
    if not (estructura["sin_duplicados"] and estructura["coincide_con_las_etiquetas"]):
        raise ArchivoInvalido(f"las filas del archivo no son las esperadas según el gold y las predicciones: {estructura}")
    todos_b = list(brazos) + ([brazo_muestra] if brazo_muestra else [])
    res = analizar(filas, brazos, brazo_muestra, totales_por_brazo(gold, docs, pred, todos_b), ct2_en_llm(filas, gold, pred, brazos))
    res["composicion"] = composicion(filas, brazos, brazo_muestra)
    return {"resultado": res, "estructura": estructura, "manifest": escribir(res, estructura, salida, archivo)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("archivo", "salida"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    for k in ("gold-final", "predicciones"):
        ap.add_argument(f"--{k}", type=Path)
    ap.add_argument("--brazos", nargs="+", default=["R-gpt", "F-claude"])
    ap.add_argument("--brazo-muestra", default="E-robertalex")
    ap.add_argument("--solo-composicion", action="store_true", help="agrega la composición de claves a un análisis ya generado, sin abrir el guardián (solo la hoja de lectura)")
    a = ap.parse_args(argv)
    if a.solo_composicion:
        try:
            print(json.dumps(agregar_composicion(a.archivo, a.salida, a.brazos, a.brazo_muestra), ensure_ascii=False))
        except ArchivoInvalido as e:
            print("NO CALCULADO:", e, file=sys.stderr)
            return 2
        return 0
    if not (a.gold_final and a.predicciones):
        ap.error("se requieren --gold-final y --predicciones (salvo con --solo-composicion)")
    try:
        r = correr(a.archivo, a.gold_final, a.predicciones, a.salida, a.brazos, a.brazo_muestra)
    except (ArchivoInvalido, ef.EvaluacionNoAutorizada) as e:
        print("NO CALCULADO:", e, file=sys.stderr)
        return 2
    res = r["resultado"]
    print(json.dumps({"estructura": r["estructura"], "por_brazo": {b: {k: v[k] for k in ("errores", "leidas", "no_leidas", "con_causa", "compartidos", "exclusivos")} for b, v in res["por_brazo"].items()},
                      "salida": str(a.salida)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
