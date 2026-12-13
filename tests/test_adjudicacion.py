"""Flujo de adjudicación (Fase 5): registro validado de la decisión final ante un desacuerdo, integrado con
src/agreement/acuerdo.py::listar_desacuerdos. Todos los datos son SINTÉTICOS."""
from __future__ import annotations

import pytest

from src.agreement.acuerdo import listar_desacuerdos
from src.annotation.adjudicacion import (casos_para_el_tutor, completar_tabla_desacuerdos, pendientes_de_adjudicar, registrar_adjudicacion,
                                         registrar_escalamiento)
from src.annotation.registro_anotaciones import AnotacionInvalida

SI = {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": "operador"}]}
NO = {"es_obligacion": "no"}
SI_PROHIBICION = {"es_obligacion": "si", "pares": [{"tipo": "prohibicion", "destinatario": "operador"}]}


def test_una_adjudicacion_valida():
    a = registrar_adjudicacion("f1", SI, "El deber recae en el prestador, no en la autoridad.", "nancy",
                               regla_manual_aplicada="R6", anotacion_a="OBLIGACION", anotacion_b="POTESTAD")
    assert a["fuente_etiqueta"] == "ADJUDICADA" and a["regla_manual_aplicada"] == "R6"


def test_decision_final_invalida_se_rechaza():
    with pytest.raises(AnotacionInvalida):
        registrar_adjudicacion("f1", {"es_obligacion": "tal vez"}, "justificación", "nancy")


def test_justificacion_vacia_se_rechaza():
    with pytest.raises(AnotacionInvalida):
        registrar_adjudicacion("f1", SI, "   ", "nancy")


def test_sin_adjudicador_se_rechaza():
    with pytest.raises(AnotacionInvalida):
        registrar_adjudicacion("f1", SI, "justificación", "")


def test_no_exige_regla_del_manual_si_el_caso_no_corresponde_a_ninguna():
    a = registrar_adjudicacion("f1", NO, "No hay contenido normativo, es una cita descriptiva.", "nancy")
    assert a["regla_manual_aplicada"] is None


def test_pendientes_de_adjudicar_se_integra_con_listar_desacuerdos():
    frag_ids = ["f1", "f2", "f3"]
    y1 = ["OBLIGACION", "OBLIGACION", "NINGUNA"]
    y2 = ["OBLIGACION", "PROHIBICION", "PERMISO"]                      # f2 y f3 en desacuerdo
    desacuerdos = listar_desacuerdos(frag_ids, y1, y2, "nancy", "otro")
    assert set(desacuerdos.frag_id) == {"f2", "f3"}

    pendientes_iniciales = pendientes_de_adjudicar(desacuerdos)
    assert set(pendientes_iniciales) == {"f2", "f3"}

    adj_f2 = registrar_adjudicacion("f2", SI_PROHIBICION, "El verbo es 'no podrá', se confirma la B.", "nancy")
    pendientes_tras_una = pendientes_de_adjudicar(desacuerdos, [adj_f2])
    assert pendientes_tras_una == ["f3"]


# ---------------------------------------------------------------------------------------------------------------- escalamiento al tutor
def _tabla():
    from src.agreement.acuerdo import tabla_desacuerdos
    return tabla_desacuerdos({"f1": {"A": "x", "B": "y", "C": None}, "f2": {"A": "x", "B": "y", "C": None}, "f3": {"A": "x", "B": "y", "C": None}})


def test_un_escalamiento_exige_motivo_y_quien_lo_hizo_y_no_decide_nada():
    e = registrar_escalamiento("f1", "El tercero tampoco puede decidir si el sujeto es el regulado.", "nancy")
    assert e["estado"] == "ESCALADO_AL_TUTOR" and e["decision_final"] is None and e["fuente_etiqueta"] is None
    with pytest.raises(AnotacionInvalida):
        registrar_escalamiento("f1", "  ", "nancy")
    with pytest.raises(AnotacionInvalida):
        registrar_escalamiento("f1", "motivo", "")


def test_un_caso_escalado_sigue_pendiente_y_aparece_para_el_tutor_hasta_que_se_adjudique():
    t = _tabla()
    escalado = registrar_escalamiento("f2", "No hay regla aplicable", "nancy")
    resuelto = registrar_adjudicacion("f1", SI, "Deber del prestador", "nancy")
    assert pendientes_de_adjudicar(t.rename(columns={"unidad": "frag_id"}), [resuelto, escalado]) == ["f2", "f3"]
    assert casos_para_el_tutor([resuelto, escalado]) == ["f2"]
    definitivo = registrar_adjudicacion("f2", SI, "El tutor decidió: es obligación", "nancy")
    assert casos_para_el_tutor([resuelto, escalado, definitivo]) == []
    assert pendientes_de_adjudicar(t.rename(columns={"unidad": "frag_id"}), [resuelto, escalado, definitivo]) == ["f3"]


def test_la_tabla_de_desacuerdos_se_completa_con_la_justificacion_y_la_marca_de_tutor():
    t = _tabla()
    registros = [registrar_adjudicacion("f1", SI, "Deber del prestador", "nancy"),
                 registrar_escalamiento("f2", "No hay regla aplicable", "nancy")]
    c = completar_tabla_desacuerdos(t, registros).set_index("unidad")
    assert c.loc["f1", "justificacion"] == "Deber del prestador" and not c.loc["f1", "escalar_a_tutor"]
    assert c.loc["f2", "justificacion"] == "No hay regla aplicable" and c.loc["f2", "escalar_a_tutor"]
    assert __import__("pandas").isna(c.loc["f3", "justificacion"]) and not c.loc["f3", "escalar_a_tutor"]            # sin registro: queda vacío
    assert t.justificacion.isna().all() and not t.escalar_a_tutor.any()                           # la tabla original no se modifica
    # una adjudicación posterior quita la marca de tutor
    c2 = completar_tabla_desacuerdos(t, registros + [registrar_adjudicacion("f2", SI, "Decidió el tutor", "nancy")]).set_index("unidad")
    assert c2.loc["f2", "justificacion"] == "Decidió el tutor" and not c2.loc["f2", "escalar_a_tutor"]
