"""Esquema de anotación individual (Fase 5): campos obligatorios, reglas de validación y conversión a las
estructuras que consume src/agreement/acuerdo.py. Todos los datos son SINTÉTICOS."""
from __future__ import annotations

import pytest

from src.agreement.acuerdo import kappa_cohen_por_clase
from src.annotation.registro_anotaciones import (AnotacionInvalida, a_secuencias_tarea_a, a_spans_tarea_b,
                                                  nueva_anotacion, validar_anotacion)


def test_una_anotacion_minima_valida_con_valores_por_defecto():
    a = nueva_anotacion("f1", "nancy", "OBLIGACION")
    assert a["estado"] == "ANOTADO" and a["fuente_etiqueta"] == "HUMANA" and a["categoria_tematica"] is None


def test_tipo_deontico_invalido_se_rechaza():
    with pytest.raises(AnotacionInvalida):
        nueva_anotacion("f1", "nancy", "OBLIGATORIO")            # no es una de las 6 clases


def test_estado_invalido_se_rechaza():
    with pytest.raises(AnotacionInvalida):
        nueva_anotacion("f1", "nancy", "OBLIGACION", estado="LISTO")


def test_sugerencia_ia_sin_origen_declarado_se_rechaza():
    with pytest.raises(AnotacionInvalida):
        nueva_anotacion("f1", "", "OBLIGACION", fuente_etiqueta="SUGERENCIA_IA")


def test_sugerencia_ia_con_origen_declarado_es_valida():
    a = nueva_anotacion("f1", "gpt-5.5", "OBLIGACION", fuente_etiqueta="SUGERENCIA_IA")
    assert a["fuente_etiqueta"] == "SUGERENCIA_IA" and a["annotator_id"] == "gpt-5.5"


def test_categoria_tematica_invalida_se_rechaza():
    with pytest.raises(AnotacionInvalida):
        nueva_anotacion("f1", "nancy", "OBLIGACION", categoria_tematica="OTRA")


def test_categoria_tematica_valida_se_acepta():
    a = nueva_anotacion("f1", "nancy", "OBLIGACION", categoria_tematica="CALIDAD")
    assert a["categoria_tematica"] == "CALIDAD"


def test_spans_solo_se_permiten_en_obligacion_o_prohibicion():
    with pytest.raises(AnotacionInvalida):
        nueva_anotacion("f1", "nancy", "PERMISO", spans=[{"tipo": "SUJETO", "char_start": 0, "char_end": 5}])
    a = nueva_anotacion("f1", "nancy", "PROHIBICION", spans=[{"tipo": "SUJETO", "char_start": 0, "char_end": 5}])
    assert a["spans"][0]["tipo"] == "SUJETO"


def test_tipo_de_span_invalido_se_rechaza():
    with pytest.raises(AnotacionInvalida):
        nueva_anotacion("f1", "nancy", "OBLIGACION", spans=[{"tipo": "VERBO", "char_start": 0, "char_end": 5}])


def test_offsets_de_span_invalidos_se_rechazan():
    with pytest.raises(AnotacionInvalida):
        nueva_anotacion("f1", "nancy", "OBLIGACION", spans=[{"tipo": "SUJETO", "char_start": 5, "char_end": 2}])


def test_fecha_invalida_se_rechaza():
    with pytest.raises(AnotacionInvalida):
        validar_anotacion({"frag_id": "f1", "annotator_id": "nancy", "fecha_anotacion": "ayer",
                           "tipo_deontico": "OBLIGACION", "estado": "ANOTADO", "version": "v1", "fuente_etiqueta": "HUMANA"})


def test_falta_un_campo_obligatorio_se_rechaza():
    with pytest.raises(AnotacionInvalida):
        validar_anotacion({"frag_id": "f1", "tipo_deontico": "OBLIGACION", "estado": "ANOTADO", "version": "v1", "fuente_etiqueta": "HUMANA"})


def test_a_secuencias_tarea_a_exige_los_mismos_fragmentos_en_el_mismo_orden():
    a = [nueva_anotacion("f1", "nancy", "OBLIGACION"), nueva_anotacion("f2", "nancy", "PROHIBICION")]
    b = [nueva_anotacion("f2", "otro", "PROHIBICION"), nueva_anotacion("f1", "otro", "OBLIGACION")]
    with pytest.raises(AnotacionInvalida):
        a_secuencias_tarea_a(a, b)


def test_a_secuencias_tarea_a_se_integra_con_kappa_de_cohen():
    a = [nueva_anotacion(f"f{i}", "nancy", c) for i, c in enumerate(["OBLIGACION", "PROHIBICION", "NINGUNA", "OBLIGACION"])]
    b = [nueva_anotacion(f"f{i}", "otro", c) for i, c in enumerate(["OBLIGACION", "PROHIBICION", "NINGUNA", "PROHIBICION"])]
    y1, y2, ids = a_secuencias_tarea_a(a, b)
    assert ids == ["f0", "f1", "f2", "f3"]
    tabla = kappa_cohen_por_clase(y1, y2, ["OBLIGACION", "PROHIBICION", "NINGUNA"])
    fila = tabla[tabla.clase == "TODAS (multiclase)"].iloc[0]
    assert fila.po == pytest.approx(0.75)                              # 3 de 4 coinciden


def test_sujeto_implicito_es_incompatible_con_un_span_sujeto():
    with pytest.raises(AnotacionInvalida):
        nueva_anotacion("f1", "nancy", "OBLIGACION", sujeto_implicito=True,
                        spans=[{"tipo": "SUJETO", "char_start": 0, "char_end": 5}])


def test_sujeto_implicito_true_sin_span_sujeto_es_valido():
    a = nueva_anotacion("f1", "nancy", "OBLIGACION", sujeto_implicito=True,
                        spans=[{"tipo": "ACCION", "char_start": 0, "char_end": 20}])
    assert a["sujeto_implicito"] is True


def test_sujeto_tipo_solo_aplica_a_spans_sujeto():
    with pytest.raises(AnotacionInvalida):
        nueva_anotacion("f1", "nancy", "OBLIGACION", spans=[{"tipo": "ACCION", "char_start": 0, "char_end": 5, "sujeto_tipo": "autoridad"}])


def test_sujeto_tipo_invalido_se_rechaza():
    with pytest.raises(AnotacionInvalida):
        nueva_anotacion("f1", "nancy", "OBLIGACION", spans=[{"tipo": "SUJETO", "char_start": 0, "char_end": 5, "sujeto_tipo": "otro"}])


def test_sujeto_tipo_autoridad_es_valido_caso_r6():
    # caso real R6: "la ARCOTEL deberá emitir su pronunciamiento..."
    a = nueva_anotacion("f1", "nancy", "OBLIGACION",
                        spans=[{"tipo": "SUJETO", "char_start": 0, "char_end": 12, "sujeto_tipo": "autoridad"},
                               {"tipo": "PLAZO", "char_start": 40, "char_end": 70, "periodicidad": "quince (15) días"}])
    assert a["spans"][0]["sujeto_tipo"] == "autoridad" and a["spans"][1]["periodicidad"] == "quince (15) días"


def test_a_spans_tarea_b_agrupa_por_fragmento():
    a = [nueva_anotacion("f1", "nancy", "OBLIGACION", spans=[{"tipo": "SUJETO", "char_start": 0, "char_end": 5},
                                                             {"tipo": "ACCION", "char_start": 6, "char_end": 10}])]
    m = a_spans_tarea_b(a)
    assert m == {"f1": [("SUJETO", 0, 5), ("ACCION", 6, 10)]}
