"""Acuerdo entre anotadores: κ de Cohen por clase, α de Krippendorff (nominal y spans), matriz de confusión y
desacuerdos. TODOS los datos de este archivo son SINTÉTICOS, generados para probar el cálculo — ninguno es una
anotación humana real y ninguno debe citarse como tal en ningún reporte."""
from __future__ import annotations

import pytest

from src.agreement.acuerdo import (alpha_krippendorff_nominal, alpha_krippendorff_spans, kappa_cohen_por_clase,
                                   listar_desacuerdos, matriz_confusion_anotadores)

CLASES = ["obligacion", "prohibicion", "ninguna"]


# ------------------------------------------------------------------ kappa de Cohen (datos sintéticos)
def test_acuerdo_perfecto_da_kappa_1_en_todas_las_clases():
    y = ["obligacion", "prohibicion", "ninguna", "obligacion", "ninguna"]
    t = kappa_cohen_por_clase(y, y, CLASES)
    assert (t.kappa.dropna() == 1.0).all()


def test_kappa_de_un_ejemplo_calculado_a_mano():
    # 10 fragmentos sintéticos, 8 coinciden y 2 no (ambos desacuerdos involucran "obligacion" vs "ninguna")
    y1 = ["obligacion"] * 5 + ["ninguna"] * 5
    y2 = ["obligacion"] * 4 + ["ninguna"] * 1 + ["obligacion"] * 1 + ["ninguna"] * 4
    t = kappa_cohen_por_clase(y1, y2, ["obligacion", "ninguna"])
    fila = t[t.clase == "obligacion"].iloc[0]
    # po = 8/10 = 0.8; p1(obligacion)=0.5, p2(obligacion)=0.5 -> pe = 0.5*0.5 + 0.5*0.5 = 0.5
    assert fila.po == pytest.approx(0.8) and fila.pe == pytest.approx(0.5)
    assert fila.kappa == pytest.approx((0.8 - 0.5) / (1 - 0.5))


def test_y1_y_y2_de_distinto_largo_lanza_error():
    with pytest.raises(ValueError):
        kappa_cohen_por_clase(["obligacion"], ["obligacion", "ninguna"], CLASES)


def test_desacuerdo_sistematico_da_kappa_negativo():
    y1 = ["obligacion", "ninguna"] * 5
    y2 = ["ninguna", "obligacion"] * 5                      # siempre lo contrario
    t = kappa_cohen_por_clase(y1, y2, ["obligacion", "ninguna"])
    assert (t.kappa.dropna() < 0).all()


# ------------------------------------------------------------------ matriz de confusión y desacuerdos (sintéticos)
def test_matriz_de_confusion_entre_anotadores():
    y1 = ["obligacion", "obligacion", "ninguna"]
    y2 = ["obligacion", "ninguna", "ninguna"]
    m = matriz_confusion_anotadores(y1, y2, CLASES)
    assert m.loc["obligacion", "obligacion"] == 1
    assert m.loc["obligacion", "ninguna"] == 1
    assert m.loc["ninguna", "ninguna"] == 1
    assert m.values.sum() == 3


def test_listar_desacuerdos_solo_trae_las_filas_distintas():
    frag_ids = ["f1", "f2", "f3"]
    y1 = ["obligacion", "obligacion", "ninguna"]
    y2 = ["obligacion", "ninguna", "ninguna"]
    d = listar_desacuerdos(frag_ids, y1, y2, "A", "B")
    assert d.frag_id.tolist() == ["f2"] and d.A.tolist() == ["obligacion"] and d.B.tolist() == ["ninguna"]


# ------------------------------------------------------------------ alfa de Krippendorff, nominal (sintético, calculado a mano)
def test_alfa_de_acuerdo_perfecto_es_1():
    datos = {"u1": {"A": "x", "B": "x"}, "u2": {"A": "y", "B": "y"}, "u3": {"A": "x", "B": "x"}}
    r = alpha_krippendorff_nominal(datos)
    assert r["alpha"] == pytest.approx(1.0) and r["n_unidades_pareables"] == 3


def test_alfa_calculado_a_mano_con_4_unidades():
    # 2 unidades de acuerdo (x,x) y (y,y), 2 unidades de desacuerdo cruzado (x,y) y (y,x) -> alpha = 0.125 (ver docstring del test)
    datos = {"u1": {"A": "x", "B": "x"}, "u2": {"A": "y", "B": "y"}, "u3": {"A": "x", "B": "y"}, "u4": {"A": "y", "B": "x"}}
    r = alpha_krippendorff_nominal(datos)
    assert r["alpha"] == pytest.approx(0.125, abs=1e-6)
    assert r["n_valores"] == 8 and r["n_unidades_pareables"] == 4


def test_alfa_ignora_unidades_con_un_solo_anotador():
    datos = {"u1": {"A": "x", "B": "x"}, "u2": {"A": "y", "B": "y"}, "u3": {"A": "x", "B": None}}
    r = alpha_krippendorff_nominal(datos)
    assert r["n_unidades_pareables"] == 2 and r["alpha"] == pytest.approx(1.0)


def test_sin_ninguna_unidad_pareable_alpha_es_nan():
    r = alpha_krippendorff_nominal({"u1": {"A": "x", "B": None}})
    assert r["n_unidades_pareables"] == 0
    import math
    assert math.isnan(r["alpha"])


# ------------------------------------------------------------------ alfa de Krippendorff sobre spans, a nivel de carácter (sintético)
def test_spans_identicos_dan_alfa_1():
    anotaciones = {"f1": {"A": [("SUJETO", 0, 5), ("ACCION", 6, 10)], "B": [("SUJETO", 0, 5), ("ACCION", 6, 10)]}}
    r = alpha_krippendorff_spans(anotaciones, {"f1": 10})
    assert r["alpha"] == pytest.approx(1.0)


def test_un_corrimiento_de_un_caracter_en_el_limite_baja_el_alfa_pero_sigue_alto():
    # "SUJETO" 0-5 vs 0-4: un solo carácter (posición 4) en desacuerdo sobre 10 -> alfa alto pero < 1
    anotaciones = {"f1": {"A": [("SUJETO", 0, 5)], "B": [("SUJETO", 0, 4)]}}
    r = alpha_krippendorff_spans(anotaciones, {"f1": 10})
    assert 0.5 < r["alpha"] < 1.0


def test_span_completamente_distinto_da_alfa_bajo():
    anotaciones = {"f1": {"A": [("SUJETO", 0, 5)], "B": [("PLAZO", 5, 10)]}}
    r = alpha_krippendorff_spans(anotaciones, {"f1": 10})
    assert r["alpha"] < 0.3
