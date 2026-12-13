"""Copias entre entrenamiento y evaluación: la cifra principal es la de validation sin copias. Datos SINTÉTICOS."""
from __future__ import annotations

import math

import pytest

from src.eval import copias as c


def acierto(y, p):
    return sum(a == b for a, b in zip(y, p)) / len(y)


def test_una_copia_es_texto_identico_o_casi_duplicado_de_train():
    h_tr = [c.huella("uno"), c.huella("dos"), c.huella("tres")]
    g_tr = [-1, 7, -1]
    h_ev = [c.huella("uno"), c.huella("otro"), c.huella("distinto"), c.huella("solo")]
    g_ev = [-1, 7, 99, -1]
    m = c.marcar_copias(h_ev, g_ev, h_tr, g_tr)
    assert m.tolist() == [True, True, False, False]           # idéntico; mismo grupo que train; grupo sin train; sin nada
    assert c.marcar_copias(h_ev, [-1, -1, -1, -1], h_tr, g_tr).tolist() == [True, False, False, False]


def test_el_grupo_sin_grupo_no_empareja_nada():
    h = [c.huella("a"), c.huella("b")]
    assert c.marcar_copias(h, [-1, -1], [c.huella("x")], [-1]).tolist() == [False, False]


def test_largos_distintos_se_rechazan():
    with pytest.raises(ValueError):
        c.marcar_copias(["a"], [1, 2], ["b"], [1])
    with pytest.raises(ValueError):
        c.con_y_sin_copias(acierto, ["a"], ["a", "b"], [True])


def test_la_metrica_se_calcula_en_los_tres_subconjuntos_a_mano():
    y = ["A", "A", "B", "B", "A", "B"]
    p = ["A", "A", "B", "B", "B", "A"]                         # las dos primeras parejas son copias y se aciertan; el resto, la mitad
    copia = [True, True, True, True, False, False]
    r = c.con_y_sin_copias(acierto, y, p, copia)
    assert r["sin_copias"] == pytest.approx(0.0) and r["solo_copias"] == pytest.approx(1.0) and r["completo"] == pytest.approx(4 / 6)
    assert (r["n"], r["n_con_copia"], r["n_sin_copia"]) == (6, 4, 2) and r["proporcion_con_copia"] == pytest.approx(4 / 6)


def test_un_subconjunto_vacio_da_nan_y_no_falla():
    r = c.con_y_sin_copias(acierto, ["A", "B"], ["A", "B"], [True, True])
    assert math.isnan(r["sin_copias"]) and r["solo_copias"] == 1.0 and r["completo"] == 1.0
    r2 = c.con_y_sin_copias(acierto, ["A"], ["A"], [False])
    assert math.isnan(r2["solo_copias"]) and r2["sin_copias"] == 1.0
