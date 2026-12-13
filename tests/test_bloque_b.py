"""Bloque B de las observaciones del tutor (convergencia del SVM de B2; fuga frente a tamaño): SINTÉTICO; solo funciones puras y datos de juguete; no lee train ni validation reales."""
import importlib.util
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]


def _cargar(nombre):
    spec = importlib.util.spec_from_file_location(nombre, RAIZ / "tools" / f"{nombre}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


cv = _cargar("convergencia_svm_b2")
ft = _cargar("fuga_frente_a_tamano")

CONFIG = {"C": 1.0, "max_features": 50, "ngramas": [1, 2], "sublinear_tf": True, "class_weight": "balanced", "semilla": 42}
TEXTOS = ["el prestador deberá informar", "se prohíbe instalar torres", "la agencia podrá autorizar", "definiciones del reglamento", "el operador deberá entregar el reporte", "queda prohibido ceder"] * 5
ETQ = ["si", "si", "si", "no", "si", "si"] * 5


def test_la_escalera_y_el_umbral_son_los_registrados():
    assert cv.ESCALERA == (1_000, 10_000, 100_000, 1_000_000) and cv.UMBRAL_CAMBIO == 0.005
    assert ft.SEMILLAS == tuple(range(42, 52)) and ft.K == 5 and ft.SEMILLA_PLIEGUES == 42 and ft.PARAMS == {"C": 50.78, "max_features": 30_000, "ngram_max": 2}


def test_pipeline_svm_informa_convergencia_e_iteraciones():
    pipe, ok, it = cv.pipeline_svm(TEXTOS, ETQ, 1_000, CONFIG)
    assert ok is True and 1 <= it <= 1_000
    assert list(pipe.predict(["el prestador deberá informar"])) == ["si"]
    _, ok2, it2 = cv.pipeline_svm(TEXTOS, ETQ, 1, CONFIG)                         # un solo paso: no converge y lo avisa
    assert ok2 is False and it2 == 1


def test_lectura_de_la_convergencia_usa_el_umbral_y_el_signo():
    orig = {"f1_si": 0.90, "f1_macro_tipo": 0.80}
    assert cv.lectura(orig, {"f1_si": 0.903, "f1_macro_tipo": 0.801})["cambia"] is False
    r = cv.lectura(orig, {"f1_si": 0.90, "f1_macro_tipo": 0.79})
    assert r["cambia"] is True and r["delta_f1_macro_tipo"] == -0.01
    assert "ningún valor" in cv.lectura(orig, None)["frase"]


def test_f1s_calcula_si_y_tipo_solo_sobre_la_mascara():
    tipo_de = lambda t: "mandato" if "deberá" in t else "prohibicion"
    obl = [t for t, e in zip(TEXTOS, ETQ) if e == "si"]
    cab = cv.entrenar_cabezas(TEXTOS, ETQ, obl, [tipo_de(t) for t in obl], 1_000, CONFIG)
    tipo_val = {i: tipo_de(TEXTOS[i]) for i, e in enumerate(ETQ) if e == "si"}
    todo = cv.f1s(cab, TEXTOS, ETQ, tipo_val, np.ones(len(TEXTOS), dtype=bool))
    assert todo["n"] == len(TEXTOS) and 0 <= todo["f1_si"] <= 1 and todo["f1_macro_tipo"] == 1.0
    mitad = np.arange(len(TEXTOS)) < 6
    assert cv.f1s(cab, TEXTOS, ETQ, tipo_val, mitad)["n"] == 6 and cv.f1s(cab, TEXTOS, ETQ, tipo_val, np.zeros(len(TEXTOS), dtype=bool))["n"] == 0


def test_el_recorte_aleatorio_quita_lo_mismo_que_la_purga_por_pliegue_y_es_reproducible():
    partes = [(np.arange(0, 80), np.arange(80, 100)), (np.arange(20, 100), np.arange(0, 20))]
    r1 = ft.recorte_aleatorio(partes, [10, 5], 42)
    r2 = ft.recorte_aleatorio(partes, [10, 5], 42)
    assert [len(tr) for tr, _ in r1] == [70, 75] and all(np.array_equal(a[0], b[0]) for a, b in zip(r1, r2))
    assert all(set(tr) <= set(p[0]) for (tr, _), p in zip(r1, partes)) and all(np.array_equal(te, p[1]) for (_, te), p in zip(r1, partes))     # la prueba no cambia
    assert not np.array_equal(ft.recorte_aleatorio(partes, [10, 5], 43)[0][0], r1[0][0])                                                   # otra semilla, otro recorte


def test_lectura_de_la_fuga_frente_a_tamano_compara_con_el_minimo_de_las_replicas():
    r = ft.lectura(0.90, 0.80, [0.89, 0.90, 0.895])
    assert r["delta_total"] == 0.1 and r["delta_tamano"] == round(0.9 - np.mean([0.89, 0.90, 0.895]), 4) and "excede" in r["frase"]
    r2 = ft.lectura(0.90, 0.892, [0.89, 0.90, 0.895])
    assert "no se distingue" in r2["frase"]
