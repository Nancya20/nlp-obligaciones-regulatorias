"""Métricas del esquema aprobado. Datos SINTÉTICOS con resultados calculados a mano; ningún split real."""
from __future__ import annotations

import math

import pytest

from src.eval import metricas_aprobado as m

KW = {"n_boot": 60, "semilla": 7}


def si(*pares):
    return {"es_obligacion": "si", "pares": [{"tipo": t, "destinatario": d} for t, d in pares]}


NO = {"es_obligacion": "no"}


def fila(tabla, clase):
    return tabla[tabla.clase == clase].iloc[0]


# ------------------------------------------------------------------------------------------------- es_obligacion
def test_f1_binario_de_si_con_sin_prediccion_contada_como_no():
    gold = [si(("mandato", "operador")), si(("mandato", "operador")), si(("mandato", "operador")), NO, NO]
    pred = [si(("mandato", "operador")), NO, None, si(("mandato", "operador")), NO]
    t = m.evaluar_es_obligacion(gold, pred, **KW)
    b = m.f1_binario(t)
    assert (fila(t, "si").tp, fila(t, "si").fp, fila(t, "si").fn) == (1, 1, 2)
    assert b["f1"] == pytest.approx(2 / 5) and b["precision"] == pytest.approx(1 / 2) and b["recall"] == pytest.approx(1 / 3)
    igual = m.f1_binario(m.evaluar_es_obligacion(gold, [pred[0], NO, NO, pred[3], NO], **KW))
    assert igual["f1"] == b["f1"]                                                  # None y «no» dan el mismo F1
    assert m.resumen_sin_prediccion(pred) == {"n_fragmentos": 5, "n_sin_prediccion": 1, "tasa_sin_prediccion": pytest.approx(0.2)}


def test_la_tasa_sin_prediccion_reconoce_none_y_la_etiqueta():
    r = m.resumen_sin_prediccion([None, m.SIN_PREDICCION, NO])
    assert r["n_sin_prediccion"] == 2 and r["tasa_sin_prediccion"] == pytest.approx(2 / 3)
    assert math.isnan(m.resumen_sin_prediccion([])["tasa_sin_prediccion"])


# ------------------------------------------------------------------------------------------------- tipo (multietiqueta)
GOLD = [si(("mandato", "operador"), ("prohibicion", "operador")),     # tipos {mandato, prohibicion}
        si(("habilitacion", "regulador")),                             # {habilitacion}
        si(("mandato", None)),                                         # {mandato}, destinatario vacío
        NO]                                                            # no obligación: no entra a tipo
PRED = [si(("mandato", "operador")),                                   # {mandato}
        si(("mandato", "regulador")),                                  # {mandato} (error)
        NO,                                                            # sin tipos: FN
        si(("mandato", "operador"))]                                   # FP de es_obligacion, ignorado en tipo


def test_f1_multietiqueta_por_tipo_calculado_a_mano():
    t = m.evaluar_tipo(GOLD, PRED, **KW)
    mand, proh, hab = fila(t, "mandato"), fila(t, "prohibicion"), fila(t, "habilitacion")
    assert (mand.tp, mand.fp, mand.fn) == (1, 1, 1) and mand.f1 == pytest.approx(0.5)
    assert (proh.tp, proh.fp, proh.fn) == (0, 0, 1) and proh.f1 == 0
    assert (hab.tp, hab.fp, hab.fn) == (0, 0, 1) and hab.f1 == 0
    assert fila(t, "macro-F1").f1 == pytest.approx(0.5 / 3)
    assert fila(t, "micro-F1").f1 == pytest.approx(2 / (2 + 1 + 3))


def test_un_fragmento_que_no_es_obligacion_en_el_gold_no_cambia_tipo_pero_si_es_obligacion():
    sin_extra = m.evaluar_tipo(GOLD[:3], PRED[:3], **KW)
    con_extra = m.evaluar_tipo(GOLD, PRED, **KW)
    assert sin_extra[["clase", "tp", "fp", "fn"]].equals(con_extra[["clase", "tp", "fp", "fn"]])
    assert fila(m.evaluar_es_obligacion(GOLD, PRED, **KW), "si").fp == 1


def test_sin_prediccion_cuenta_como_falso_negativo_de_todos_sus_tipos():
    a = m.evaluar_tipo(GOLD[:3], [PRED[0], PRED[1], None], **KW)
    b = m.evaluar_tipo(GOLD[:3], PRED[:3], **KW)
    assert a[["clase", "tp", "fp", "fn"]].equals(b[["clase", "tp", "fp", "fn"]])


# ------------------------------------------------------------------------------------------------- destinatario
def test_el_vacio_tiene_su_f1_pero_no_entra_al_macro():
    t = m.evaluar_destinatario(GOLD[:3], PRED[:3], **KW)["f1"]
    assert fila(t, "operador").f1 == pytest.approx(1.0)          # f0 acierta operador
    assert fila(t, "regulador").f1 == pytest.approx(1.0)         # f1 acierta regulador
    vacio = fila(t, "vacio")
    assert vacio.f1 == 0 and not vacio.en_macro and (vacio.tp, vacio.fp, vacio.fn) == (0, 0, 1)
    macro = fila(t, "macro-F1")
    ok = t[t.clase.isin(["operador", "regulador", "usuario_final"])]
    assert set(ok.en_macro) == {True}
    soporte = ok[ok.soporte > 0].f1.mean()                       # usuario_final no tiene soporte: no promedia
    assert macro.f1 == pytest.approx(soporte)
    assert "vacio" not in set(t[t.clase == "macro-F1"].clase)


def test_macro_ignora_vacio_aunque_vacio_sea_perfecto_o_nulo():
    gold = [si(("mandato", "operador")), si(("mandato", None))]
    perfecto = [si(("mandato", "operador")), si(("mandato", None))]
    malo = [si(("mandato", "operador")), si(("mandato", "regulador"))]
    tp = m.evaluar_destinatario(gold, perfecto, **KW)["f1"]
    tm = m.evaluar_destinatario(gold, malo, **KW)["f1"]
    assert fila(tp, "vacio").f1 == 1.0 and fila(tm, "vacio").f1 == 0.0
    assert fila(tp, "macro-F1").f1 == pytest.approx(1.0)
    assert fila(tm, "macro-F1").f1 == pytest.approx(1.0)         # solo operador tiene soporte y se acierta; regulador no tiene soporte en el gold


def test_jaccard_principal_y_masi_secundaria_con_solapamiento_parcial():
    gold = [si(("mandato", "operador"), ("mandato", "regulador"))]
    pred = [si(("mandato", "operador"))]
    s = m.evaluar_destinatario(gold, pred, **KW)["similitud"]
    d = s[s.conjunto == "destinatarios"].set_index("metrica")
    assert d.loc["jaccard", "media"] == pytest.approx(1 / 2) and d.loc["masi", "media"] == pytest.approx(1 / 3)   # J · M, con M = 2/3 (uno contiene al otro)
    assert bool(d.loc["jaccard", "principal"]) and not bool(d.loc["masi", "principal"])
    p = s[s.conjunto == "pares"].set_index("metrica")
    assert p.loc["jaccard", "media"] == pytest.approx(1 / 2) and p.loc["masi", "media"] == pytest.approx(1 / 3)


def test_similitud_de_pares_distingue_tipo_aunque_el_destinatario_coincida():
    gold = [si(("mandato", "operador"))]
    pred = [si(("prohibicion", "operador"))]
    s = m.evaluar_destinatario(gold, pred, **KW)["similitud"]
    assert s[(s.conjunto == "destinatarios") & (s.metrica == "jaccard")].media.iloc[0] == pytest.approx(1.0)
    assert s[(s.conjunto == "pares") & (s.metrica == "jaccard")].media.iloc[0] == pytest.approx(0.0)


def test_similitud_con_sin_prediccion_es_cero_y_dos_vacios_es_uno():
    s = m.evaluar_destinatario([si(("mandato", "operador"))], [None], **KW)["similitud"]
    assert (s.media == 0).all()
    assert m._jaccard(frozenset(), frozenset()) == 1.0 and m._masi(frozenset(), frozenset()) == 1.0


# ------------------------------------------------------------------------------------------------- bootstrap por documento y validaciones
def test_el_bootstrap_por_documento_reporta_documentos_y_marca_ic_poco_fiable():
    gold = [si(("mandato", "operador"))] * 4 + [NO] * 2
    pred = [si(("mandato", "operador")), si(("mandato", "operador")), NO, NO, NO, si(("mandato", "operador"))]
    grupos = ["d1", "d1", "d2", "d2", "d3", "d3"]
    con = m.evaluar_es_obligacion(gold, pred, grupos, **KW)
    sin = m.evaluar_es_obligacion(gold, pred, **KW)
    assert fila(con, "si").f1 == fila(sin, "si").f1
    assert set(con.n_documentos) == {3} and con.ic_poco_fiable.all() and set(con.metodo) == {"por_documento"} and set(sin.metodo) == {"simple"}
    assert m.evaluar_es_obligacion(gold, pred, grupos, **KW).equals(con)         # misma semilla, mismo resultado
    s = m.evaluar_destinatario(gold[:4], pred[:4], grupos[:4], **KW)["similitud"]
    assert set(s.n_documentos) == {2} and s.ic_poco_fiable.all()


def test_entradas_invalidas_se_rechazan():
    with pytest.raises(ValueError):
        m.evaluar_es_obligacion([si()], [NO], **KW)                              # gold «si» sin pares
    with pytest.raises(ValueError):
        m.evaluar_es_obligacion([NO], [None, None], **KW)                        # largos distintos
    with pytest.raises(ValueError):
        m.evaluar_es_obligacion([NO], [si(("otro", "operador"))], **KW)          # tipo fuera del esquema
    with pytest.raises(ValueError):
        m.evaluar_es_obligacion([NO], [si(("mandato", "otro"))], **KW)           # sin «otro»
    with pytest.raises(ValueError):
        m.evaluar_es_obligacion([None], [NO], **KW)                              # el gold no puede faltar
    with pytest.raises(ValueError, match="no hay fragmentos que sean obligación"):
        m.evaluar_tipo([NO, NO], [NO, NO], **KW)


def test_evaluar_ejes_junta_los_tres_ejes_y_tolera_un_gold_sin_obligaciones():
    r = m.evaluar_ejes(GOLD, PRED, ["a", "a", "b", "b"], **KW)
    assert set(r) == {"es_obligacion", "tipo", "destinatario", "sin_prediccion"} and set(r["destinatario"]) == {"f1", "similitud"}
    vacio = m.evaluar_ejes([NO, NO], [NO, None], **KW)
    assert vacio["tipo"] is None and vacio["destinatario"] is None and vacio["sin_prediccion"]["n_sin_prediccion"] == 1


def test_normalizar_trata_none_y_cadena_vacia_como_vacio_y_acepta_si_sin_pares_en_prediccion():
    n = m.normalizar(si(("mandato", None), ("habilitacion", "")))
    assert n["destinatarios"] == frozenset({"vacio"}) and n["tipos"] == frozenset({"mandato", "habilitacion"})
    p = m.normalizar({"es_obligacion": "si"})
    assert p["es"] == "si" and not p["tipos"] and not p["pares"]
    assert m.SIN_PREDICCION == "SIN_PREDICCION"


def test_el_gold_si_sin_tipo_con_mayoria_cuenta_en_extraccion_y_se_excluye_del_eje_tipo():
    import pytest as _pytest
    from src.eval import metricas_aprobado as ma
    SIN_TIPO = {"es_obligacion": "si", "pares": [], "sin_tipo": True}
    MAND = {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": "operador"}]}
    NO_ = {"es_obligacion": "no", "pares": []}
    assert ma.normalizar(SIN_TIPO, gold=True)["sin_tipo"] is True and ma.normalizar(MAND, gold=True)["sin_tipo"] is False
    with _pytest.raises(ValueError, match="al menos un par"):
        ma.normalizar({"es_obligacion": "si", "pares": []}, gold=True)                    # sin la marca, el gold «sí» sin pares sigue siendo inválido
    gold = [MAND, MAND, SIN_TIPO, NO_] * 3
    pred = [MAND, MAND, MAND, NO_] * 3
    docs = ["a", "b", "c", "d"] * 3
    es = ma.evaluar_es_obligacion(gold, pred, docs, n_boot=10)
    assert int(es[es.clase == "si"]["soporte"].iloc[0]) == 9                              # los 3 «sí sin tipo» cuentan en extracción (6 + 3)
    tipo = ma.evaluar_tipo(gold, pred, docs, n_boot=10)
    assert int(tipo[tipo.clase == "mandato"]["soporte"].iloc[0]) == 6                      # y no entran al eje tipo
    dest = ma.evaluar_destinatario(gold, pred, docs, n_boot=10)
    assert int(dest["f1"][dest["f1"].clase == "operador"]["soporte"].iloc[0]) == 6
