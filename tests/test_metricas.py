"""Métricas con IC bootstrap por clase: conteos, casos límite, remuestreo por documento vs simple, comparación pareada."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.eval import metricas as M

CL = ["OBLIGACION", "PROHIBICION", "PERMISO", "NINGUNA"]


def test_conteos_y_prf_puntuales_coinciden_con_el_calculo_a_mano():
    y = ["OBLIGACION", "OBLIGACION", "PROHIBICION", "PERMISO", "NINGUNA", "NINGUNA"]
    p = ["OBLIGACION", "PROHIBICION", "PROHIBICION", "NINGUNA", "NINGUNA", "NINGUNA"]
    t = M.evaluar_con_ic(M.conteos_tarea_a(y, p, CL), CL, grupos=list("aabbcc"), n_boot=200)
    o = t.set_index("clase")
    assert o.loc["OBLIGACION", ["precision", "recall", "f1"]].tolist() == [1.0, 0.5, pytest.approx(2 / 3)]
    assert o.loc["PROHIBICION", ["precision", "recall", "f1"]].tolist() == [0.5, 1.0, pytest.approx(2 / 3)]
    assert o.loc["PERMISO", "recall"] == 0 and np.isnan(o.loc["PERMISO", "precision"]) and o.loc["PERMISO", "f1"] == 0     # sin predicciones: precisión indefinida, F1 = 0
    assert o.loc["NINGUNA", "precision"] == pytest.approx(2 / 3) and o.loc["NINGUNA", "recall"] == 1.0
    assert o.loc["micro-F1", "f1"] == pytest.approx(4 / 6)                                                               # micro-F1 = exactitud en una sola etiqueta


def test_clase_ausente_del_gold_y_de_las_predicciones_no_esta_definida_y_no_entra_al_macro():
    y, p = ["OBLIGACION", "NINGUNA"], ["OBLIGACION", "NINGUNA"]
    t = M.evaluar_con_ic(M.conteos_tarea_a(y, p, CL), CL, grupos=["a", "b"], n_boot=100).set_index("clase")
    assert np.isnan(t.loc["PROHIBICION", "f1"]) and t.loc["macro-F1", "f1"] == 1.0          # macro sobre las clases con soporte (2), no 4


def test_predicciones_perfectas_dan_ic_degenerado_en_uno():
    y = ["OBLIGACION", "PERMISO", "NINGUNA", "PROHIBICION"] * 10
    t = M.evaluar_con_ic(M.conteos_tarea_a(y, y, CL), CL, grupos=[f"d{i // 4}" for i in range(40)], n_boot=300, min_soporte=1).set_index("clase")     # 10 casos por clase: se baja el umbral de la regla de 20
    assert (t.loc[CL, "f1"] == 1).all() and (t.loc[CL, "f1_lo"] == 1).all() and (t.loc[CL, "f1_hi"] == 1).all()


def test_el_ic_contiene_la_estimacion_y_es_reproducible():
    rng = np.random.default_rng(0)
    y = rng.choice(CL, size=300)
    p = np.where(rng.random(300) < 0.75, y, rng.choice(CL, size=300))
    g = [f"d{i // 15}" for i in range(300)]
    c = M.conteos_tarea_a(y, p, CL)
    a = M.evaluar_con_ic(c, CL, g, n_boot=500, semilla=1)
    b = M.evaluar_con_ic(c, CL, g, n_boot=500, semilla=1)
    pd.testing.assert_frame_equal(a, b)
    ok = a.dropna(subset=["f1_lo"])
    assert ((ok.f1_lo <= ok.f1) & (ok.f1 <= ok.f1_hi)).all()


def test_por_documento_es_mas_ancho_que_el_simple_cuando_los_documentos_difieren():
    rng = np.random.default_rng(3)
    y, p, g = [], [], []
    for d in range(12):                                   # documentos con acierto muy distinto entre sí (mismas plantillas dentro de cada uno)
        acierto = 0.95 if d % 2 == 0 else 0.35
        for _ in range(40):
            yy = rng.choice(CL)
            y.append(yy); p.append(yy if rng.random() < acierto else rng.choice(CL)); g.append(f"d{d}")
    c = M.conteos_tarea_a(y, p, CL)
    doc = M.evaluar_con_ic(c, CL, g, "por_documento", n_boot=1000).set_index("clase").loc["micro-F1"]
    sim = M.evaluar_con_ic(c, CL, g, "simple", n_boot=1000).set_index("clase").loc["micro-F1"]
    assert (doc.f1_hi - doc.f1_lo) > 1.5 * (sim.f1_hi - sim.f1_lo)


def test_con_pocos_documentos_el_ic_se_marca_poco_fiable():
    y = ["OBLIGACION", "NINGUNA"] * 30
    t = M.evaluar_con_ic(M.conteos_tarea_a(y, y, CL), CL, [f"d{i % 4}" for i in range(60)], n_boot=100)
    assert t.ic_poco_fiable.all() and (t.n_documentos == 4).all()
    assert "⚠" in M.formatear(t).clase.iloc[0]


def test_el_metodo_por_documento_exige_grupos():
    with pytest.raises(ValueError):
        M.evaluar_con_ic(M.conteos_tarea_a(["NINGUNA"], ["NINGUNA"], CL), CL, None, "por_documento")


def test_comparacion_pareada_detecta_una_diferencia_clara_y_no_una_nula():
    rng = np.random.default_rng(5)
    y = rng.choice(CL, size=600)
    g = [f"d{i // 20}" for i in range(600)]
    bueno = np.where(rng.random(600) < 0.9, y, rng.choice(CL, size=600))
    malo = np.where(rng.random(600) < 0.5, y, rng.choice(CL, size=600))
    cb, cm = (M.conteos_tarea_a(y, x, CL) for x in (bueno, malo))
    d = M.bootstrap_diferencia(cb, cm, CL, g, n_boot=500).set_index("clase")
    assert d.loc["macro-F1", "ic_lo"] > 0 and not d.loc["macro-F1", "contiene_cero"]
    # diferencia nula por construcción: A y B fallan en la misma cantidad de fragmentos, A en los documentos pares y B en los impares
    a, b = y.copy(), y.copy()
    desplaza = {c: CL[(CL.index(c) + 1) % len(CL)] for c in CL}
    for i in range(600):
        if i % 10 == 0:
            (a if (i // 20) % 2 == 0 else b)[i] = desplaza[y[i]]
    n = M.bootstrap_diferencia(M.conteos_tarea_a(y, a, CL), M.conteos_tarea_a(y, b, CL), CL, g, n_boot=500).set_index("clase")
    assert abs(n.loc["macro-F1", "diferencia"]) < 0.02 and n.loc["macro-F1", "contiene_cero"]


def test_matriz_confusion_coincide_con_el_calculo_a_mano():
    # A mano: real OBLIGACION (4 casos) -> 3 aciertos, 1 predicho PROHIBICION
    #         real PROHIBICION (2 casos) -> 1 acierto, 1 predicho NINGUNA
    #         real PERMISO (0 casos): fila entera en 0
    #         real NINGUNA (2 casos) -> 2 aciertos
    y = ["OBLIGACION", "OBLIGACION", "OBLIGACION", "OBLIGACION", "PROHIBICION", "PROHIBICION", "NINGUNA", "NINGUNA"]
    p = ["OBLIGACION", "OBLIGACION", "OBLIGACION", "PROHIBICION", "PROHIBICION", "NINGUNA", "NINGUNA", "NINGUNA"]
    m = M.matriz_confusion(y, p, CL)
    assert m.loc["OBLIGACION"].tolist() == [3, 1, 0, 0]
    assert m.loc["PROHIBICION"].tolist() == [0, 1, 0, 1]
    assert m.loc["PERMISO"].tolist() == [0, 0, 0, 0]
    assert m.loc["NINGUNA"].tolist() == [0, 0, 0, 2]
    assert m.values.sum() == len(y)                                    # todo fragmento cae en exactamente una celda


def test_matriz_confusion_normalizada_por_fila_suma_uno_y_deja_nan_sin_soporte():
    y = ["OBLIGACION"] * 4 + ["PROHIBICION"] * 2
    p = ["OBLIGACION", "OBLIGACION", "OBLIGACION", "PROHIBICION", "PROHIBICION", "NINGUNA"]
    n = M.matriz_confusion_normalizada(M.matriz_confusion(y, p, CL))
    assert n.loc["OBLIGACION"].tolist() == [0.75, 0.25, 0, 0]
    assert n.loc["PROHIBICION", "PROHIBICION"] == 0.5 and n.loc["PROHIBICION", "NINGUNA"] == 0.5
    assert n.loc["PERMISO"].isna().all()                               # sin casos reales de PERMISO: NaN, no 0
    assert n.loc["NINGUNA"].isna().all()


def test_matriz_confusion_rechaza_una_clase_fuera_del_catalogo():
    with pytest.raises(ValueError):
        M.matriz_confusion(["OBLIGACION", "OTRA_NO_DEFINIDA"], ["OBLIGACION", "OBLIGACION"], CL)


def test_exportar_matriz_confusion_escribe_los_tres_archivos_y_los_csv_cuadran(tmp_path):
    y = ["OBLIGACION", "OBLIGACION", "PROHIBICION", "NINGUNA"]
    p = ["OBLIGACION", "PROHIBICION", "PROHIBICION", "NINGUNA"]
    m = M.matriz_confusion(y, p, CL)
    n = M.matriz_confusion_normalizada(m)
    rutas = M.exportar_matriz_confusion(m, n, tmp_path, "prueba")
    assert set(rutas) == {"conteos", "normalizada", "figura"}
    for r in rutas.values():
        assert r.exists() and r.stat().st_size > 0
    releido = pd.read_csv(rutas["conteos"], index_col=0)
    assert releido.loc["OBLIGACION", "OBLIGACION"] == 1 and releido.loc["OBLIGACION", "PROHIBICION"] == 1


def test_tarea_b_exacto_y_solapamiento():
    gold = [[("SUJETO", 0, 10), ("PLAZO", 20, 30)], [("SUJETO", 5, 9)]]
    pred = [[("SUJETO", 0, 10), ("PLAZO", 22, 30)], [("SUJETO", 5, 8), ("ACCION", 0, 3)]]
    tipos = ["SUJETO", "ACCION", "PLAZO"]
    ex = M.conteos_tarea_b(gold, pred, tipos, "exacto").sum(axis=0)
    assert ex[0].tolist() == [1, 1, 1] and ex[1].tolist() == [0, 1, 0] and ex[2].tolist() == [0, 1, 1]
    so = M.conteos_tarea_b(gold, pred, tipos, "solapamiento", iou_min=0.5).sum(axis=0)
    assert so[0].tolist() == [2, 0, 0] and so[2].tolist() == [1, 0, 0]                  # 0.5+ de solapamiento cuenta como acierto


def test_una_clase_con_menos_de_20_casos_en_el_gold_se_reporta_solo_de_forma_descriptiva():
    """Regla de la autora (2026-09-22): con menos de 20 casos, sin intervalos de confianza y declarado."""
    rng = np.random.default_rng(11)
    y = ["OBLIGACION"] * 60 + ["NINGUNA"] * 60 + ["PROHIBICION"] * 8
    p = list(y)
    for i in rng.choice(len(y), 20, replace=False):
        p[i] = "NINGUNA"
    grupos = [f"d{i % 12}" for i in range(len(y))]
    t = M.evaluar_con_ic(M.conteos_tarea_a(y, p, CL), CL, grupos, n_boot=300).set_index("clase")
    assert t.loc["PROHIBICION", "solo_descriptiva"] and np.isnan(t.loc["PROHIBICION", ["f1_lo", "f1_hi", "precision_lo", "recall_hi"]]).all()
    assert not np.isnan(t.loc["PROHIBICION", "f1"])                            # la estimación puntual sí se conserva
    assert not t.loc["OBLIGACION", "solo_descriptiva"] and not np.isnan(t.loc["OBLIGACION", "f1_lo"])
    assert bool(t.loc["PERMISO", "solo_descriptiva"])                            # 0 casos también es < 20
    f = M.formatear(t.reset_index())
    fila = f[f.clase.str.startswith("PROHIBICION")].iloc[0]
    assert "†" in fila.clase and "descriptivo" in fila.F1 and "[" not in fila.F1
    assert "[" in f[f.clase.str.startswith("OBLIGACION")].iloc[0].F1


def test_el_umbral_de_casos_es_parametro():
    y = ["OBLIGACION"] * 15 + ["NINGUNA"] * 15
    t = M.evaluar_con_ic(M.conteos_tarea_a(y, y, CL), CL, [f"d{i % 6}" for i in range(30)], n_boot=100, min_soporte=10).set_index("clase")
    assert not t.loc["OBLIGACION", "solo_descriptiva"] and not np.isnan(t.loc["OBLIGACION", "f1_lo"])
