"""Comparación estadística de configuraciones: McNemar exacto + Holm sobre una FAMILIA DE CONTRASTES FIJADA ANTES DEL TEST
(`docs/decisiones/plan_analisis_estadistico.md`, 2026-11-07) y la regla para elegir el mejor modelo.

Brazos del diseño V4: B1 (reglas), B2 (TF-IDF + SVM; B2-logreg como referencia), Z-gpt y Z-claude (zero-shot), F-gpt y F-claude (few-shot), R-gpt y R-claude (RAG),
E-robertalex y E-beto (fine-tuning; E-beto solo si alcanzan el tiempo y la GPU). Un contraste con un brazo ausente se OMITE y se registra; nunca se sustituye por otro.

Acierto por fragmento: criterio `completo` (`es_obligacion` correcto y, si es obligación, conjunto de tipos EXACTO) para H1 y «mejor frente a B2»; `tipo` (conjunto de tipos exacto,
solo fragmentos que son obligación en el gold) para H2; `extraccion` (`es_obligacion` correcto) para H3. Una predicción faltante cuenta como «no».

No abre ningún split protegido: recibe gold y predicciones ya cargados.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from .metricas_aprobado import normalizar
from .perturbacion import mcnemar_exacto

FRONTERA = ("gpt", "claude")
ENCODERS = ("robertalex", "beto")
BRAZOS = ("B1", "B2", "B2-logreg", *[f"{e}-{m}" for e in ("Z", "F", "R") for m in FRONTERA], *[f"E-{m}" for m in ENCODERS])
CRITERIOS = ("completo", "extraccion", "tipo")
ALFA = 0.05


# ------------------------------------------------------------------ acierto por fragmento
def acierto(gold, pred, criterio: str = "completo") -> bool | None:
    """True/False, o None si el criterio no aplica al fragmento (criterio `tipo` con un gold que no es obligación)."""
    if criterio not in CRITERIOS:
        raise ValueError(f"criterio debe ser uno de {CRITERIOS}")
    g, p = normalizar(gold, gold=True), normalizar(pred)
    es_ok = (p["es"] == "si") == (g["es"] == "si")                     # SIN_PREDICCION cuenta como «no»
    if criterio == "extraccion":
        return es_ok
    if g["es"] != "si":
        return None if criterio == "tipo" else es_ok
    if g.get("sin_tipo"):                                              # «si» en el gold sin ningún tipo con mayoría: el tipo no se puede evaluar; cuenta solo la extracción
        return None if criterio == "tipo" else es_ok
    tipos_ok = p["es"] == "si" and p["tipos"] == g["tipos"]
    return tipos_ok if criterio == "tipo" else (es_ok and tipos_ok)


def aciertos(gold: Sequence, pred: Sequence, criterio: str = "completo") -> list[bool | None]:
    if len(gold) != len(pred):
        raise ValueError("gold y pred deben tener el mismo largo")
    return [acierto(g, p, criterio) for g, p in zip(gold, pred)]


# ------------------------------------------------------------------ McNemar exacto pareado
def mcnemar_pareado(gold: Sequence, pred_a: Sequence, pred_b: Sequence, criterio: str = "completo") -> dict:
    """McNemar exacto de A frente a B sobre los fragmentos donde el criterio aplica. b = A acierta y B falla; c = al revés.
    `mejor` es «A» si b > c, «B» si c > b, «empate» si no."""
    a, b = aciertos(gold, pred_a, criterio), aciertos(gold, pred_b, criterio)
    pares = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pares:
        raise ValueError("el criterio no aplica a ningún fragmento")
    r = mcnemar_exacto([x for x, _ in pares], [y for _, y in pares])
    return {**r, "n": len(pares), "mejor": "A" if r["b"] > r["c"] else "B" if r["c"] > r["b"] else "empate"}


# ------------------------------------------------------------------ Holm
def holm(pvalores: Mapping[str, float], alfa: float = ALFA) -> pd.DataFrame:
    """Corrección de Holm (descendente por pasos). Devuelve `contraste`, `p`, `p_holm`, `rechaza`, ordenada por p.
    p_holm(i) = máx_{j ≤ i} mín(1, (m − j + 1)·p(j)) con p(1) ≤ … ≤ p(m); se rechaza si p_holm ≤ alfa. Controla el error de tipo I de la familia."""
    if not 0 < alfa < 1:
        raise ValueError("alfa debe estar en (0, 1)")
    items = sorted(pvalores.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    if any(not (0.0 <= p <= 1.0) for _, p in items):
        raise ValueError("los p deben estar entre 0 y 1")
    ajustados, previo = [], 0.0
    for j, (_, p) in enumerate(items):
        previo = max(previo, min(1.0, (m - j) * p))
        ajustados.append(previo)
    return pd.DataFrame({"contraste": [k for k, _ in items], "p": [p for _, p in items], "p_holm": ajustados,
                         "rechaza": [a <= alfa for a in ajustados]})


# ------------------------------------------------------------------ elegir el mejor (empate = diferencia no significativa; decide el costo)
def mejor_en(metrica: Mapping[str, float], costo: Mapping[str, float] | None = None, *, gold: Sequence | None = None,
             predicciones: Mapping[str, Sequence] | None = None, criterio: str = "completo", alfa: float = ALFA, desempate: Sequence[str] | None = None) -> str:
    """Brazo con la métrica más alta. **Empate** (decisión de la autora, 2026-11-07): dos configuraciones empatan si su diferencia NO es significativa
    (McNemar exacto con Holm, sobre los aciertos del `criterio`); entre las empatadas decide el MENOR COSTO por fragmento. Sin `gold` y `predicciones`
    no se puede probar significancia y solo hay empate si la métrica es exactamente igual. Si hay empate y falta el costo de algún empatado, ValueError.
    `desempate` (opcional, decidido ANTES de ver resultados): orden de preferencia entre brazos con el MISMO costo; sin él, el orden alfabético del nombre (comportamiento original)."""
    if not metrica:
        raise ValueError("no hay brazos para comparar")
    tope = max(metrica.values())
    cima = sorted(k for k, v in metrica.items() if v == tope)
    if gold is not None and predicciones is not None:
        base = cima[0] if len(cima) == 1 else min((k for k in cima if costo and k in costo), key=lambda k: costo[k], default=cima[0])
        otros = {k: mcnemar_pareado(gold, predicciones[base], predicciones[k], criterio) for k in metrica if k != base and k in predicciones}
        h = holm({k: v["p"] for k, v in otros.items()}, alfa).set_index("contraste") if otros else None
        empatados = sorted({base} | {k for k, v in otros.items() if not (h.loc[k, "rechaza"] and v["b"] > v["c"])} | set(cima))
    else:
        empatados = cima
    if len(empatados) == 1:
        return empatados[0]
    if costo is None or any(k not in costo for k in empatados):
        raise ValueError(f"empate entre {empatados} y falta el costo para desempatar")
    orden = {k: i for i, k in enumerate(desempate or ())}
    return min(empatados, key=lambda k: (costo[k], orden.get(k, len(orden)), k))


def _tope(metrica: Mapping[str, float], costo: Mapping[str, float] | None = None) -> str:
    """Brazo con la métrica más alta; si varios la igualan, el de menor costo (o el primero por nombre si no hay costo)."""
    tope = max(metrica.values())
    cima = sorted(k for k, v in metrica.items() if v == tope)
    return min(cima, key=lambda k: ((costo or {}).get(k, 0.0), k))


def seleccionar_brazos(f1_extraccion: Mapping[str, float], f1_tipo: Mapping[str, float], costo: Mapping[str, float] | None = None, *,
                       gold: Sequence | None = None, predicciones: Mapping[str, Sequence] | None = None, alfa: float = ALFA, desempate: Sequence[str] | None = None) -> dict:
    """Mejor brazo en extracción (F1 de es_obligacion; empates con el criterio `extraccion`) y en clasificación (F1 macro de tipo; criterio `tipo`),
    y el mejor E y el mejor R de cada una. Se calcula con cifras de VALIDATION y queda fijado antes de abrir el test."""
    def de(familia, metrica, criterio):
        sub = {k: v for k, v in metrica.items() if k.startswith(familia + "-")}
        return mejor_en(sub, costo, gold=gold, predicciones=predicciones, criterio=criterio, alfa=alfa, desempate=desempate) if sub else None
    kw = {"gold": gold, "predicciones": predicciones, "alfa": alfa, "desempate": desempate}
    return {"mejor_extraccion": mejor_en(f1_extraccion, costo, criterio="extraccion", **kw), "mejor_tipo": mejor_en(f1_tipo, costo, criterio="tipo", **kw),
            "mejor_E_tipo": de("E", f1_tipo, "tipo"), "mejor_R_tipo": de("R", f1_tipo, "tipo"),
            "mejor_E_extraccion": de("E", f1_extraccion, "extraccion"), "mejor_R_extraccion": de("R", f1_extraccion, "extraccion")}


def significativamente_peores_en_extraccion(gold: Sequence, predicciones: Mapping[str, Sequence], f1_extraccion: Mapping[str, float],
                                            alfa: float = ALFA, costo: Mapping[str, float] | None = None) -> tuple[set[str], pd.DataFrame]:
    """Brazos significativamente peores que el mejor en extracción: McNemar exacto (criterio `extraccion`) de cada brazo contra el mejor, con Holm
    sobre esas comparaciones (familia de selección, aparte de la familia de hipótesis). Devuelve (conjunto, tabla)."""
    disponibles = {k: v for k, v in f1_extraccion.items() if k in predicciones}
    mejor = _tope(disponibles, costo)                      # referencia = la métrica más alta (un empate no cambia la referencia)
    r = {k: mcnemar_pareado(gold, predicciones[mejor], predicciones[k], "extraccion") for k in predicciones if k != mejor}
    if not r:
        return set(), pd.DataFrame()
    h = holm({k: v["p"] for k, v in r.items()}, alfa).set_index("contraste")
    tabla = pd.DataFrame([{"brazo": k, "contra": mejor, "b": v["b"], "c": v["c"], "p": v["p"], "p_holm": h.loc[k, "p_holm"],
                           "peor": bool(h.loc[k, "rechaza"] and v["b"] > v["c"])} for k, v in r.items()])
    return set(tabla[tabla.peor].brazo), tabla


def elegir_prototipo(f1_extraccion: Mapping[str, float], f1_tipo: Mapping[str, float], peores_en_extraccion: set[str],
                     costo: Mapping[str, float] | None = None, *, gold: Sequence | None = None,
                     predicciones: Mapping[str, Sequence] | None = None, alfa: float = ALFA, desempate: Sequence[str] | None = None) -> str:
    """Regla del prototipo (autora, 2026-11-07): el de mayor F1 macro de tipo entre los que NO son significativamente peores en extracción;
    los empates (diferencia no significativa en tipo, McNemar exacto con Holm) los decide el costo. El destinatario se reporta y no decide."""
    candidatos = {k: v for k, v in f1_tipo.items() if k in f1_extraccion and k not in peores_en_extraccion}
    if not candidatos:
        raise ValueError("ningún brazo cumple la condición de extracción")
    sub_pred = {k: predicciones[k] for k in candidatos} if predicciones is not None else None
    return mejor_en(candidatos, costo, gold=gold, predicciones=sub_pred, criterio="tipo", alfa=alfa, desempate=desempate)


# ------------------------------------------------------------------ la familia de contrastes prefijada
def familia_de_contrastes(brazos: Sequence[str], seleccion: Mapping[str, str | None]) -> tuple[list[dict], list[dict]]:
    """(contrastes, omitidos). La familia es la del plan:
      H1: R frente a Z (mismo modelo de frontera) y cada E frente a cada Z.   H2: mejor E frente a mejor R en tipo.
      H3: mejor R frente a mejor E en extracción.                             Mejor E frente a B2 y mejor R frente a B2 (enmienda del 2026-11-17; antes, un «mejor modelo» global).
    `seleccion` trae `mejor_E_tipo`, `mejor_R_tipo`, `mejor_E_extraccion`, `mejor_R_extraccion`, `mejor_E_B2` y `mejor_R_B2` (selección DENTRO de cada familia, sin un «mejor modelo» global; enmienda del 2026-11-17).
    Criterio de acierto por contraste (autora, 2026-11-07): H1 y «mejor frente a B2» usan `completo`; H2, `tipo` (conjunto de tipos exacto, solo fragmentos
    que son obligación en el gold); H3, `extraccion` (es_obligacion correcto). Un contraste cuyo brazo no está se omite y se registra el motivo."""
    presentes, contrastes, omitidos = set(brazos), [], []

    def agregar(cid, hip, a, b, nota="", criterio="completo"):
        if a is None or b is None or a not in presentes or b not in presentes:
            omitidos.append({"id": cid, "hipotesis": hip, "a": a, "b": b, "motivo": "brazo ausente"})
        elif a == b:
            omitidos.append({"id": cid, "hipotesis": hip, "a": a, "b": b, "motivo": "los dos brazos son el mismo"})
        else:
            contrastes.append({"id": cid, "hipotesis": hip, "a": a, "b": b, "criterio": criterio, "nota": nota})

    for g in FRONTERA:
        agregar(f"H1:R-{g}_vs_Z-{g}", "H1", f"R-{g}", f"Z-{g}")
    for e in ENCODERS:
        for g in FRONTERA:
            agregar(f"H1:E-{e}_vs_Z-{g}", "H1", f"E-{e}", f"Z-{g}")
    agregar("H2:mejorE_vs_mejorR_tipo", "H2", seleccion.get("mejor_E_tipo"), seleccion.get("mejor_R_tipo"),
            "mejores elegidos en validation por F1 macro de tipo; acierto = conjunto de tipos exacto, solo en fragmentos que son obligación en el gold", "tipo")
    agregar("H3:mejorR_vs_mejorE_extraccion", "H3", seleccion.get("mejor_R_extraccion"), seleccion.get("mejor_E_extraccion"),
            "mejores elegidos en validation por F1 de es_obligacion; acierto = es_obligacion correcto", "extraccion")
    agregar("MEJOR_E_vs_B2", "mejor_vs_B2", seleccion.get("mejor_E_B2"), "B2")
    agregar("MEJOR_R_vs_B2", "mejor_vs_B2", seleccion.get("mejor_R_B2"), "B2")
    return contrastes, omitidos


def comparar_familia(gold: Sequence, predicciones: Mapping[str, Sequence], contrastes: Sequence[dict], alfa: float = ALFA) -> pd.DataFrame:
    """McNemar exacto de cada contraste y Holm sobre TODA la familia. Columnas: id, hipotesis, a, b, criterio, n, b_a_acierta_b_falla, c_a_falla_b_acierta,
    p, p_holm, rechaza, mejor (el brazo que gana, si rechaza)."""
    if not contrastes:
        return pd.DataFrame()
    r = {c["id"]: mcnemar_pareado(gold, predicciones[c["a"]], predicciones[c["b"]], c["criterio"]) for c in contrastes}
    h = holm({k: v["p"] for k, v in r.items()}, alfa).set_index("contraste")
    filas = []
    for c in contrastes:
        v = r[c["id"]]
        gana = (c["a"] if v["mejor"] == "A" else c["b"] if v["mejor"] == "B" else None) if h.loc[c["id"], "rechaza"] else None
        filas.append({"id": c["id"], "hipotesis": c["hipotesis"], "a": c["a"], "b": c["b"], "criterio": c["criterio"], "n": v["n"],
                      "b_a_acierta_b_falla": v["b"], "c_a_falla_b_acierta": v["c"], "p": v["p"], "p_holm": float(h.loc[c["id"], "p_holm"]),
                      "rechaza": bool(h.loc[c["id"], "rechaza"]), "gana": gana})
    return pd.DataFrame(filas)
