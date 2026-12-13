"""Flujo de adjudicación (Fase 5 del plan, sección 5): cuando dos anotadores no coinciden, registra la decisión
final, su justificación y la regla del manual aplicada — nunca "se queda la de fulano" sin más. Se apoya en
`src/agreement/acuerdo.py::listar_desacuerdos` para saber qué fragmentos necesitan adjudicación.

Como con `src/annotation/registro_anotaciones.py`, este módulo valida y construye registros; no los persiste ni
decide nada por su cuenta — la decisión siempre la toma un humano (la investigadora, normalmente).
"""
from __future__ import annotations

import datetime as dt
from typing import Sequence

import pandas as pd

from .registro_anotaciones import AnotacionInvalida, validar_decision_aprobada


def registrar_adjudicacion(frag_id: str, decision_final: dict, justificacion: str, adjudicador: str, *,
                           regla_manual_aplicada: str | None = None, anotacion_a: str | None = None,
                           anotacion_b: str | None = None, fecha: str | None = None) -> dict:
    """Construye y valida un registro de adjudicación (`AnotacionInvalida` si no cumple el esquema).
    `decision_final` es una decisión del ESQUEMA APROBADO: `{"es_obligacion": "si"|"no", "subtipo_no_obligacion": None|"constitutiva",
    "pares": [{"tipo": ..., "destinatario": None|...}]}` (ver `registro_anotaciones.validar_decision_aprobada`): con «si», al menos un
    par (el destinatario puede quedar vacío); con «no», sin pares y subtipo constitutiva opcional. Ya no se acepta una de las 6 clases
    antiguas.
    `regla_manual_aplicada` referencia una regla ya aprobada del manual (p. ej. `"R3"` de
    `annotation/propuestas_reglas_sujeto.md`, una vez apruebe alguna la investigadora); puede quedar en `None` si
    el caso no corresponde a ninguna regla aprobada todavía — pero entonces la `justificacion` debe bastar por sí
    sola (no se acepta vacía en ningún caso). El registro queda con `fuente_etiqueta = "ADJUDICADA"` (nunca
    `HUMANA` a secas: una adjudicación es un tercer veredicto sobre un desacuerdo, no una anotación de primera
    mano)."""
    validar_decision_aprobada(decision_final)
    if not justificacion or not justificacion.strip():
        raise AnotacionInvalida("la adjudicación exige una justificación no vacía")
    if not adjudicador or not adjudicador.strip():
        raise AnotacionInvalida("la adjudicación exige quién la hizo (adjudicador)")
    decision_final = {"es_obligacion": decision_final["es_obligacion"], "subtipo_no_obligacion": decision_final.get("subtipo_no_obligacion"),
                      "pares": [dict(p, destinatario=p.get("destinatario")) for p in (decision_final.get("pares") or [])]}
    return {"frag_id": frag_id, "decision_final": decision_final, "justificacion": justificacion.strip(),
            "adjudicador": adjudicador.strip(), "regla_manual_aplicada": regla_manual_aplicada,
            "anotacion_a": anotacion_a, "anotacion_b": anotacion_b, "fecha": fecha or dt.date.today().isoformat(),
            "fuente_etiqueta": "ADJUDICADA"}


ESTADO_ESCALADO = "ESCALADO_AL_TUTOR"


def registrar_escalamiento(frag_id: str, motivo: str, adjudicador: str, *, anotacion_a: str | None = None,
                           anotacion_b: str | None = None, fecha: str | None = None) -> dict:
    """Registro de un caso que quien adjudicó NO pudo resolver y que va al tutor. No decide nada: `decision_final` queda en None y
    `estado` = ESCALADO_AL_TUTOR. El `motivo` (por qué no se resolvió) es obligatorio, igual que la justificación de una adjudicación.
    El caso sigue contando como pendiente hasta que se registre su adjudicación definitiva (`registrar_adjudicacion`)."""
    if not motivo or not motivo.strip():
        raise AnotacionInvalida("escalar al tutor exige el motivo por el que no se resolvió")
    if not adjudicador or not adjudicador.strip():
        raise AnotacionInvalida("el escalamiento exige quién lo hizo (adjudicador)")
    return {"frag_id": frag_id, "decision_final": None, "justificacion": motivo.strip(), "adjudicador": adjudicador.strip(),
            "regla_manual_aplicada": None, "anotacion_a": anotacion_a, "anotacion_b": anotacion_b,
            "fecha": fecha or dt.date.today().isoformat(), "fuente_etiqueta": None, "estado": ESTADO_ESCALADO}


def _ultimo_por_caso(adjudicaciones: Sequence[dict]) -> dict[str, dict]:
    """El último registro de cada `frag_id` (en el orden dado): una adjudicación posterior reemplaza a un escalamiento previo."""
    return {a["frag_id"]: a for a in adjudicaciones}


def _escalado(a: dict) -> bool:
    return a.get("estado") == ESTADO_ESCALADO


def pendientes_de_adjudicar(desacuerdos: pd.DataFrame, adjudicaciones: Sequence[dict] = ()) -> list[str]:
    """`desacuerdos`: el DataFrame que devuelve `src/agreement/acuerdo.py::listar_desacuerdos` (columnas `frag_id`
    + una por anotador). Devuelve los `frag_id` que todavía no tienen adjudicación registrada — para no perder de
    vista ninguno mientras se resuelven los desacuerdos del piloto o del gold. Un caso escalado al tutor NO está resuelto:
    sigue pendiente hasta que se registre su adjudicación."""
    resueltos = {f for f, a in _ultimo_por_caso(adjudicaciones).items() if not _escalado(a)}
    return [f for f in desacuerdos.frag_id if f not in resueltos]


def casos_para_el_tutor(adjudicaciones: Sequence[dict]) -> list[str]:
    """`frag_id` escalados al tutor y aún sin adjudicación definitiva, en orden alfabético."""
    return sorted(f for f, a in _ultimo_por_caso(adjudicaciones).items() if _escalado(a))


def completar_tabla_desacuerdos(tabla: pd.DataFrame, adjudicaciones: Sequence[dict]) -> pd.DataFrame:
    """Copia de `tabla_desacuerdos` (columna `unidad`) con `justificacion` y `escalar_a_tutor` rellenadas desde los registros:
    la justificación del último registro de cada caso y `escalar_a_tutor` = True si ese último registro es un escalamiento.
    Los casos sin registro quedan como estaban (justificación vacía, `escalar_a_tutor` False)."""
    ultimo = _ultimo_por_caso(adjudicaciones)
    out = tabla.copy()
    out["justificacion"] = [ultimo[u]["justificacion"] if u in ultimo else j for u, j in zip(out["unidad"], out["justificacion"])]
    out["escalar_a_tutor"] = [_escalado(ultimo[u]) if u in ultimo else bool(e) for u, e in zip(out["unidad"], out["escalar_a_tutor"])]
    return out
