"""Métricas del esquema APROBADO (tutor, 2026-11-02): `es_obligacion` + pares (tipo, destinatario).

Reemplaza la comparación de las 6 clases deónticas. Todo se apoya en `metricas.py` (conteos por fragmento, bootstrap POR DOCUMENTO e IC) y en
`acuerdo.distancia_masi`; aquí solo se define qué se cuenta en cada eje. Una decisión es un dict como el de `registrar_adjudicacion`:
`{"es_obligacion": "si"|"no", "pares": [{"tipo": ..., "destinatario": ...|None}]}`; `None` o `SIN_PREDICCION` en las predicciones.

Ejes (decisiones del 2026-11-07, aprobadas por la autora):
  - `es_obligacion`: F1 BINARIO de la clase «si» sobre TODOS los fragmentos. `SIN_PREDICCION` cuenta como «no».
  - `tipo`: F1 MULTIETIQUETA por tipo (mandato, prohibición, habilitación) y su macro, SOLO sobre los fragmentos que el gold marca como obligación.
    Un fragmento puede tener varios pares y por tanto varios tipos; cada tipo se cuenta por separado. Si la predicción dice «no» o no hay
    predicción, el fragmento aporta un falso negativo por cada tipo del gold (nunca se excluye). Los falsos positivos de fragmentos que no son
    obligación se reflejan en el eje `es_obligacion`, no aquí.
  - `destinatario`: F1 por etiqueta, mismo universo que `tipo`. El **vacío** se reporta con su propio F1 pero el macro-F1 principal (y el micro)
    promedian SOLO operador, regulador y usuario_final, las tres categorías del OE2. Además, similitud de conjuntos sobre los destinatarios y sobre
    los pares (tipo, destinatario) de cada fragmento: **Jaccard es la cifra principal y MASI la secundaria**; ambas con IC por documento.
  - La tasa de fragmentos sin predicción se reporta APARTE (`resumen_sin_prediccion`), por configuración, además de contarlos como error.

Cada tabla trae la columna `aviso`: con menos de 10 documentos (la validación tiene 9) avisa que el IC por documento es poco fiable.
Solo con validación o datos sintéticos hasta la evaluación final: este módulo no abre ningún split protegido.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..agreement.acuerdo import distancia_masi
from ..annotation.registro_anotaciones import DESTINATARIOS, ES_OBLIGACION_VALORES, TIPOS_NORMATIVOS
from .advertencias import con_aviso
from .metricas import FN, FP, TP, conteos_tarea_a, evaluar_con_ic

SIN_PREDICCION = "SIN_PREDICCION"
DEST_VACIO = "vacio"
ETIQUETAS_DESTINATARIO = (*DESTINATARIOS, DEST_VACIO)
UMBRAL_KAPPA = 0.70


# ------------------------------------------------------------------ normalización de una decisión
def normalizar(decision, *, gold: bool = False) -> dict:
    """Decisión → {"es": "si"|"no"|SIN_PREDICCION, "tipos", "destinatarios", "pares"} (conjuntos; el vacío es `DEST_VACIO`).
    El gold debe ser válido (con «si» y al menos un par); una predicción con «si» y sin pares es válida y aporta conjuntos vacíos."""
    vacio = {"es": SIN_PREDICCION, "tipos": frozenset(), "destinatarios": frozenset(), "pares": frozenset(), "sin_tipo": False, "sin_destinatario": False}
    if decision is None or (isinstance(decision, str) and decision == SIN_PREDICCION):
        if gold:
            raise ValueError("el gold no puede estar sin decisión")
        return vacio
    if not isinstance(decision, Mapping) or decision.get("es_obligacion") not in ES_OBLIGACION_VALORES:
        raise ValueError(f"es_obligacion debe ser una de {ES_OBLIGACION_VALORES}")
    es = decision["es_obligacion"]
    if es == "no":
        return {**vacio, "es": "no"}
    pares = decision.get("pares") or []
    sin_tipo = bool(gold and not pares and isinstance(decision, Mapping) and decision.get("sin_tipo"))
    if gold and not pares and not sin_tipo:
        raise ValueError("el gold con es_obligacion = si necesita al menos un par (o la marca `sin_tipo`: «sí» sin ningún tipo con mayoría, que cuenta en extracción y se excluye del eje tipo)")
    sin_destinatario = bool(gold and pares and isinstance(decision, Mapping) and decision.get("sin_destinatario"))      # gold del post-corte: la pareja no coincide en el destinatario; cuenta en extracción y tipo, no en destinatario
    tipos, dests, ps = set(), set(), set()
    for p in pares:
        tipo, dest = p.get("tipo"), p.get("destinatario")
        dest = DEST_VACIO if dest in (None, "") else dest
        if tipo not in TIPOS_NORMATIVOS or dest not in ETIQUETAS_DESTINATARIO:
            raise ValueError(f"par inválido: tipo={tipo!r}, destinatario={dest!r}")
        tipos.add(tipo)
        dests.add(dest)
        ps.add((tipo, dest))
    return {"es": "si", "tipos": frozenset(tipos), "destinatarios": frozenset(dests), "pares": frozenset(ps), "sin_tipo": sin_tipo, "sin_destinatario": sin_destinatario}


def _normalizar_lotes(gold: Sequence, pred: Sequence) -> tuple[list[dict], list[dict]]:
    if len(gold) != len(pred):
        raise ValueError("gold y pred deben tener el mismo largo")
    return [normalizar(g, gold=True) for g in gold], [normalizar(p) for p in pred]


def _kw(grupos, kw: dict) -> dict:
    if grupos is None:
        kw = {**kw, "metodo": "simple"}
    return kw


# ------------------------------------------------------------------ sin predicción (se reporta aparte)
def resumen_sin_prediccion(pred: Sequence) -> dict:
    """Fragmentos sin predicción (None o SIN_PREDICCION): cuántos y qué proporción. Se reporta por configuración, aparte del F1."""
    n = len(pred)
    sin = sum(1 for p in pred if p is None or (isinstance(p, str) and p == SIN_PREDICCION))
    return {"n_fragmentos": n, "n_sin_prediccion": sin, "tasa_sin_prediccion": (sin / n) if n else float("nan")}


# ------------------------------------------------------------------ eje 1: es_obligacion (binario)
def evaluar_es_obligacion(gold: Sequence, pred: Sequence, grupos: Sequence | None = None, **kw) -> pd.DataFrame:
    """Tabla de `evaluar_con_ic` para las clases «si» y «no» + macro/micro; la cifra principal es la fila «si» (F1 binario). SIN_PREDICCION = «no»."""
    g, p = _normalizar_lotes(gold, pred)
    clases = ("si", "no")
    conteos = conteos_tarea_a([x["es"] for x in g], ["si" if x["es"] == "si" else "no" for x in p], clases)
    tabla = evaluar_con_ic(conteos, clases, grupos=grupos, **_kw(grupos, kw))
    tabla.insert(0, "eje", "es_obligacion")
    return con_aviso(tabla)


def f1_binario(tabla: pd.DataFrame) -> dict:
    """{"f1", "f1_lo", "f1_hi", "precision", "recall"} de la fila «si» de `evaluar_es_obligacion`."""
    fila = tabla[tabla.clase == "si"].iloc[0]
    return {c: float(fila[c]) for c in ("f1", "f1_lo", "f1_hi", "precision", "recall")}


# ------------------------------------------------------------------ conteos multietiqueta
def _conteos_multietiqueta(gold_conj: Sequence[frozenset], pred_conj: Sequence[frozenset], etiquetas: Sequence[str]) -> np.ndarray:
    c = np.zeros((len(gold_conj), len(etiquetas), 3), dtype=np.int64)
    for i, (a, b) in enumerate(zip(gold_conj, pred_conj)):
        for j, e in enumerate(etiquetas):
            c[i, j, TP] = e in a and e in b
            c[i, j, FP] = e in b and e not in a
            c[i, j, FN] = e in a and e not in b
    return c


def _solo_obligaciones(gold: Sequence, pred: Sequence, grupos: Sequence | None):
    g, p = _normalizar_lotes(gold, pred)
    idx = [i for i, x in enumerate(g) if x["es"] == "si" and not x.get("sin_tipo")]          # el gold «si» sin tipo con mayoría cuenta en extracción pero no en tipo ni destinatario
    if not idx:
        raise ValueError("no hay fragmentos que sean obligación en el gold: no se puede evaluar tipo ni destinatario")
    gg = [g[i] for i in idx]
    pp = [p[i] if p[i]["es"] == "si" else {**p[i], "tipos": frozenset(), "destinatarios": frozenset(), "pares": frozenset()} for i in idx]
    gr = None if grupos is None else [grupos[i] for i in idx]
    return gg, pp, gr


# ------------------------------------------------------------------ eje 2: tipo (F1 multietiqueta por tipo)
def evaluar_tipo(gold: Sequence, pred: Sequence, grupos: Sequence | None = None, **kw) -> pd.DataFrame:
    """F1 por tipo (multietiqueta) y macro/micro, sobre los fragmentos que son obligación según el gold."""
    gg, pp, gr = _solo_obligaciones(gold, pred, grupos)
    conteos = _conteos_multietiqueta([x["tipos"] for x in gg], [x["tipos"] for x in pp], TIPOS_NORMATIVOS)
    tabla = evaluar_con_ic(conteos, TIPOS_NORMATIVOS, grupos=gr, **_kw(gr, kw))
    tabla.insert(0, "eje", "tipo")
    return con_aviso(tabla)


# ------------------------------------------------------------------ eje 3: destinatario (F1 por etiqueta + similitud de conjuntos)
def _jaccard(a: frozenset, b: frozenset) -> float:
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def _masi(a: frozenset, b: frozenset) -> float:
    return 1.0 - distancia_masi(a, b)


def _ic_media(valores: np.ndarray, grupos: Sequence | None, n_boot: int, semilla: int, nivel: float = 0.95) -> tuple[float, float, float]:
    """Media e IC percentil; con `grupos` remuestrea documentos completos (conglomerados), si no, fragmentos."""
    media = float(valores.mean())
    rng = np.random.default_rng(semilla)
    if grupos is None:
        idx = rng.integers(0, len(valores), size=(n_boot, len(valores)))
        reps = valores[idx].mean(axis=1)
    else:
        g = np.asarray(list(grupos), dtype=object)
        docs = sorted(set(g.tolist()), key=str)
        sumas = np.array([valores[g == d].sum() for d in docs])
        cuentas = np.array([(g == d).sum() for d in docs])
        idx = rng.integers(0, len(docs), size=(n_boot, len(docs)))
        reps = sumas[idx].sum(axis=1) / cuentas[idx].sum(axis=1)
    a = (1 - nivel) / 2
    return media, float(np.quantile(reps, a)), float(np.quantile(reps, 1 - a))


def evaluar_destinatario(gold: Sequence, pred: Sequence, grupos: Sequence | None = None, *, n_boot: int = 2000, semilla: int = 42,
                         nivel: float = 0.95, min_documentos: int = 10, **kw) -> dict:
    """{"f1": tabla por etiqueta, "similitud": tabla Jaccard (principal) y MASI (secundaria)}.
    En `f1`: operador, regulador, usuario_final, macro-F1 y micro-F1 de ESAS TRES (`en_macro` = True) y la fila `vacio` con su propio F1 (`en_macro` = False)."""
    gg, pp, gr = _solo_obligaciones(gold, pred, grupos)
    mantener = [i for i, x in enumerate(gg) if not x.get("sin_destinatario")]                  # el gold sin coincidencia en el destinatario se excluye solo de este eje
    if not mantener:
        raise ValueError("no hay fragmentos con destinatario evaluable en el gold")
    gg, pp, gr = [gg[i] for i in mantener], [pp[i] for i in mantener], (None if gr is None else [gr[i] for i in mantener])
    conteos = _conteos_multietiqueta([x["destinatarios"] for x in gg], [x["destinatarios"] for x in pp], ETIQUETAS_DESTINATARIO)
    kwargs = {"n_boot": n_boot, "semilla": semilla, "nivel": nivel, "min_documentos": min_documentos, **kw}
    tres = evaluar_con_ic(conteos[:, :3], DESTINATARIOS, grupos=gr, **_kw(gr, kwargs))
    tres["en_macro"] = True
    solo_vacio = evaluar_con_ic(conteos[:, 3:], (DEST_VACIO,), grupos=gr, **_kw(gr, kwargs))
    solo_vacio = solo_vacio[solo_vacio.clase == DEST_VACIO].assign(en_macro=False)
    f1 = pd.concat([tres, solo_vacio], ignore_index=True)
    f1.insert(0, "eje", "destinatario")
    f1 = con_aviso(f1)

    filas = []
    n_docs = len(set(gr)) if gr is not None else None
    for nivel_conj, campo in (("destinatarios", "destinatarios"), ("pares", "pares")):
        for metrica, fn, principal in (("jaccard", _jaccard, True), ("masi", _masi, False)):
            v = np.array([fn(a[campo], b[campo]) for a, b in zip(gg, pp)], dtype=float)
            media, lo, hi = _ic_media(v, gr, n_boot, semilla, nivel)
            filas.append({"eje": "destinatario", "conjunto": nivel_conj, "metrica": metrica, "principal": principal, "media": media, "lo": lo, "hi": hi,
                          "n_fragmentos": len(v), "n_documentos": n_docs,
                          "ic_poco_fiable": bool(gr is not None and n_docs < min_documentos)})
    return {"f1": f1, "similitud": con_aviso(pd.DataFrame(filas))}


# ------------------------------------------------------------------ todo junto
def evaluar_ejes(gold: Sequence, pred: Sequence, grupos: Sequence | None = None, *, n_boot: int = 2000, semilla: int = 42, **kw) -> dict:
    """Los tres ejes y la tasa sin predicción. `tipo` y `destinatario` se omiten (None) si el gold no tiene ninguna obligación."""
    base = {"n_boot": n_boot, "semilla": semilla, **kw}
    out = {"es_obligacion": evaluar_es_obligacion(gold, pred, grupos, **base), "tipo": None, "destinatario": None,
           "sin_prediccion": resumen_sin_prediccion(pred)}
    try:
        out["tipo"] = evaluar_tipo(gold, pred, grupos, **base)
        out["destinatario"] = evaluar_destinatario(gold, pred, grupos, **base)
    except ValueError as e:
        if "no hay fragmentos que sean obligación" not in str(e):
            raise
    return out
