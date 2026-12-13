"""Baselines en el esquema aprobado: traducción de las 6 clases antiguas y TF-IDF por cabezas. Datos SINTÉTICOS."""
from __future__ import annotations

import pytest

from src.annotation.registro_anotaciones import CLASES_TAREA_A, validar_decision_aprobada
from src.eval import metricas_aprobado as m
from src.train import baseline as B


def test_las_seis_clases_antiguas_tienen_traduccion_y_cada_traduccion_es_valida():
    assert set(B.TRADUCCION_CLASE_ANTIGUA) == set(CLASES_TAREA_A) and len(CLASES_TAREA_A) == 6
    for clase in CLASES_TAREA_A:
        d = B.decision_desde_clase(clase)
        validar_decision_aprobada(d)                                           # el esquema aprobado la acepta tal cual


def test_tabla_de_traduccion_prohibicion_es_si_prohibicion_y_las_negativas_son_no():
    t = B.decision_desde_clase
    assert t("PROHIBICION") == {"es_obligacion": "si", "pares": [{"tipo": "prohibicion", "destinatario": None}]}
    assert t("OBLIGACION")["pares"][0]["tipo"] == "mandato"
    assert t("PERMISO")["pares"] == [{"tipo": "habilitacion", "destinatario": "operador"}]
    assert t("POTESTAD")["pares"] == [{"tipo": "habilitacion", "destinatario": "regulador"}]
    assert t("CONSTITUTIVA") == {"es_obligacion": "no", "subtipo_no_obligacion": "constitutiva"} and t("NINGUNA") == {"es_obligacion": "no"}
    with pytest.raises(ValueError):
        t("OTRA")


def test_la_traduccion_devuelve_copias_independientes():
    a = B.decision_desde_clase("OBLIGACION")
    a["pares"][0]["destinatario"] = "operador"
    assert B.decision_desde_clase("OBLIGACION")["pares"][0]["destinatario"] is None


def test_reglas_aprobado_traduce_el_detector_a_decisiones_validas():
    d = B.clasificar_reglas_aprobado("Se prohibe la instalacion de redes sin autorizacion.")
    assert d["es_obligacion"] == "si" and d["pares"][0]["tipo"] == "prohibicion" and d["pares"][0]["destinatario"] is None
    assert B.clasificar_reglas_aprobado("Un texto sin ningun marcador deontico reconocible.") == {"es_obligacion": "no"}
    for t in ("El prestador debera informar.", "El usuario podra solicitar la portabilidad.", "Texto neutro."):
        validar_decision_aprobada(B.clasificar_reglas_aprobado(t))


PLANTILLAS = [
    ("el prestador debera presentar el informe anual", {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": "operador"}]}),
    ("la arcotel debera emitir la resolucion", {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": "regulador"}]}),
    ("se prohibe al prestador el uso de frecuencias", {"es_obligacion": "si", "pares": [{"tipo": "prohibicion", "destinatario": "operador"}]}),
    ("el abonado podra solicitar el cambio de plan", {"es_obligacion": "si", "pares": [{"tipo": "habilitacion", "destinatario": "usuario_final"}]}),
    ("la arcotel podra suspender el servicio", {"es_obligacion": "si", "pares": [{"tipo": "habilitacion", "destinatario": "regulador"}]}),
    ("debera constar el registro en el expediente", {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": None}]}),
    ("se define red como conjunto de equipos", {"es_obligacion": "no", "subtipo_no_obligacion": "constitutiva"}),
    ("capitulo tercero disposiciones generales", {"es_obligacion": "no"}),
]


@pytest.mark.parametrize("modelo", ["logreg", "svm"])
def test_tfidf_aprobado_aprende_un_caso_separable_y_devuelve_decisiones_validas(modelo):
    textos = [t for t, _ in PLANTILLAS] * 5
    decisiones = [d for _, d in PLANTILLAS] * 5
    mod = B.entrenar_tfidf_aprobado(textos, decisiones, modelo, semilla=0)
    pred = B.predecir_tfidf_aprobado(mod, [t for t, _ in PLANTILLAS])
    for d in pred:
        validar_decision_aprobada(d)
    assert [p["es_obligacion"] for p in pred] == [d["es_obligacion"] for _, d in PLANTILLAS]
    gold = [d for _, d in PLANTILLAS]
    assert m.f1_binario(m.evaluar_es_obligacion(gold, pred, n_boot=30))["f1"] == pytest.approx(1.0)
    t = m.evaluar_tipo(gold, pred, n_boot=30)
    assert t[t.clase == "macro-F1"].f1.iloc[0] == pytest.approx(1.0)
    f1 = m.evaluar_destinatario(gold, pred, n_boot=30)["f1"]
    assert f1[f1.clase == "macro-F1"].f1.iloc[0] == pytest.approx(1.0) and f1[f1.clase == "vacio"].f1.iloc[0] == pytest.approx(1.0)


def test_una_obligacion_predicha_siempre_tiene_tipo_y_destinatario():
    textos = [t for t, _ in PLANTILLAS] * 5
    mod = B.entrenar_tfidf_aprobado(textos, [d for _, d in PLANTILLAS] * 5, "logreg", semilla=0)
    pred = B.predecir_tfidf_aprobado(mod, ["el prestador debera algo totalmente distinto zzz"])
    validar_decision_aprobada(pred[0])
    if pred[0]["es_obligacion"] == "si":
        assert pred[0]["pares"]


def test_entrenar_aprobado_exige_las_dos_clases_obligaciones_y_largos_iguales():
    si = {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": "operador"}]}
    with pytest.raises(ValueError):
        B.entrenar_tfidf_aprobado(["a", "b"], [si, si])                        # una sola clase en es_obligacion
    with pytest.raises(ValueError):
        B.entrenar_tfidf_aprobado(["a", "b"], [{"es_obligacion": "no"}, {"es_obligacion": "no"}])
    with pytest.raises(ValueError):
        B.entrenar_tfidf_aprobado(["a"], [si, si])
