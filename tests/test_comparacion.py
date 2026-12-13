"""McNemar exacto + Holm sobre la familia prefijada, regla del mejor modelo y avisos de validez. Datos SINTÉTICOS; ningún split real."""
from __future__ import annotations

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.eval import advertencias as adv  # noqa: E402
from src.eval import comparacion as cmp  # noqa: E402
from src.eval import metricas_aprobado as m  # noqa: E402


def si(*pares):
    return {"es_obligacion": "si", "pares": [{"tipo": t, "destinatario": d} for t, d in pares]}


NO = {"es_obligacion": "no"}
MAND = si(("mandato", "operador"))


# ------------------------------------------------------------------------------------------------- acierto por fragmento
def test_acierto_completo_exige_es_obligacion_y_el_conjunto_de_tipos_exacto():
    gold = si(("mandato", "operador"), ("prohibicion", "operador"))
    assert cmp.acierto(gold, si(("prohibicion", "regulador"), ("mandato", None))) is True        # tipos exactos; el destinatario no cuenta
    assert cmp.acierto(gold, si(("mandato", "operador"))) is False                                # falta un tipo
    assert cmp.acierto(gold, si(("mandato", "operador"), ("prohibicion", "operador"), ("habilitacion", "operador"))) is False   # sobra uno
    assert cmp.acierto(gold, NO) is False and cmp.acierto(gold, None) is False
    assert cmp.acierto(NO, NO) is True and cmp.acierto(NO, None) is True and cmp.acierto(NO, MAND) is False   # sin predicción = «no»


def test_los_criterios_secundarios():
    gold = si(("mandato", "operador"))
    assert cmp.acierto(gold, si(("prohibicion", "operador")), "extraccion") is True              # es obligación bien, tipo mal
    assert cmp.acierto(gold, si(("prohibicion", "operador")), "tipo") is False
    assert cmp.acierto(NO, NO, "tipo") is None and cmp.acierto(NO, MAND, "extraccion") is False
    with pytest.raises(ValueError):
        cmp.acierto(gold, gold, "otro")
    with pytest.raises(ValueError):
        cmp.aciertos([gold], [gold, gold])


# ------------------------------------------------------------------------------------------------- McNemar pareado
def _gold_no(n):
    return [NO] * n


def test_mcnemar_exacto_calculado_a_mano():
    gold = _gold_no(10)
    a = [NO] * 10                                                    # A acierta todo
    b6 = [MAND] * 6 + [NO] * 4                                       # B falla 6
    r = cmp.mcnemar_pareado(gold, a, b6)
    assert (r["b"], r["c"], r["n"], r["mejor"]) == (6, 0, 10, "A") and r["p"] == pytest.approx(2 / 64)
    b5 = [MAND] * 5 + [NO] * 5
    assert cmp.mcnemar_pareado(gold, a, b5)["p"] == pytest.approx(2 / 32)
    inv = cmp.mcnemar_pareado(gold, b6, a)
    assert (inv["b"], inv["c"], inv["mejor"]) == (0, 6, "B")
    assert cmp.mcnemar_pareado(gold, a, a)["mejor"] == "empate" and cmp.mcnemar_pareado(gold, a, a)["p"] == 1.0
    with pytest.raises(ValueError):
        cmp.mcnemar_pareado(gold, a, b6, "tipo")                     # el criterio no aplica a ningún fragmento


# ------------------------------------------------------------------------------------------------- Holm
def test_holm_calculado_a_mano():
    h = cmp.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert list(h.contraste) == ["d", "a", "c", "b"]
    assert h.p_holm.tolist() == pytest.approx([0.02, 0.03, 0.06, 0.06])        # 4·0,005; 3·0,01; 2·0,03; 1·0,04 → monótono hacia arriba
    assert h.rechaza.tolist() == [True, True, False, False]


def test_holm_topa_en_uno_conserva_la_monotonia_y_valida_entradas():
    h = cmp.holm({"x": 0.6, "y": 0.9})
    assert h.p_holm.tolist() == pytest.approx([1.0, 1.0]) and not h.rechaza.any()
    assert cmp.holm({"solo": 0.03}).p_holm.tolist() == pytest.approx([0.03]) and cmp.holm({"solo": 0.03}).rechaza.tolist() == [True]
    assert len(cmp.holm({})) == 0
    assert cmp.holm({"a": 0.02, "b": 0.02}).p_holm.tolist() == pytest.approx([0.04, 0.04])     # empates
    with pytest.raises(ValueError):
        cmp.holm({"a": 1.5})
    with pytest.raises(ValueError):
        cmp.holm({"a": 0.1}, alfa=0)


def test_holm_es_mas_estricto_que_sin_corregir():
    p = {f"c{i}": 0.04 for i in range(5)}
    assert all(v < 0.05 for v in p.values()) and not cmp.holm(p).rechaza.any()


# ------------------------------------------------------------------------------------------------- elegir el mejor
def test_mejor_en_con_empate_decide_el_costo():
    assert cmp.mejor_en({"A": 0.8, "B": 0.9}) == "B"
    assert cmp.mejor_en({"A": 0.9, "B": 0.9}, {"A": 5, "B": 2}) == "B"
    with pytest.raises(ValueError, match="empate"):
        cmp.mejor_en({"A": 0.9, "B": 0.9})
    with pytest.raises(ValueError):
        cmp.mejor_en({})


def test_el_empate_es_una_diferencia_no_significativa_y_el_costo_decide():
    gold = [MAND] * 20
    pred = {"A": [MAND] * 20, "B": [MAND] * 19 + [NO], "C": [NO] * 12 + [MAND] * 8}
    metrica = {"A": 0.95, "B": 0.94, "C": 0.50}
    costo = {"A": 5.0, "B": 2.0, "C": 1.0}
    # A y B no difieren de forma significativa (b = 1, c = 0, p = 1): empatan y gana el más barato aunque tenga menos F1. C es significativamente peor: no empata.
    assert cmp.mejor_en(metrica, costo, gold=gold, predicciones=pred, criterio="tipo") == "B"
    assert cmp.mejor_en(metrica, {"A": 5.0, "B": 9.0, "C": 1.0}, gold=gold, predicciones=pred, criterio="tipo") == "A"
    assert cmp.mejor_en({"A": 0.95, "C": 0.50}, costo, gold=gold, predicciones=pred, criterio="tipo") == "A"            # sin empate gana el mejor aunque cueste más
    with pytest.raises(ValueError, match="empate"):
        cmp.mejor_en(metrica, {"A": 5.0}, gold=gold, predicciones=pred, criterio="tipo")                                   # falta el costo de un empatado
    assert cmp.mejor_en(metrica, None, gold=gold, predicciones={"A": pred["A"], "C": pred["C"]}, criterio="tipo") == "A"  # B sin predicciones: no se compara


def test_seleccionar_brazos_separa_extraccion_y_tipo_y_los_mejores_de_cada_familia():
    ext = {"B2": 0.80, "R-gpt": 0.90, "R-claude": 0.88, "E-robertalex": 0.92, "Z-gpt": 0.70}
    tipo = {"B2": 0.60, "R-gpt": 0.75, "R-claude": 0.80, "E-robertalex": 0.70, "Z-gpt": 0.50}
    s = cmp.seleccionar_brazos(ext, tipo)
    assert s["mejor_extraccion"] == "E-robertalex" and s["mejor_tipo"] == "R-claude"
    assert s["mejor_R_tipo"] == "R-claude" and s["mejor_E_tipo"] == "E-robertalex" and s["mejor_R_extraccion"] == "R-gpt"
    assert cmp.seleccionar_brazos({"B2": 0.8}, {"B2": 0.6})["mejor_E_tipo"] is None


def test_los_significativamente_peores_en_extraccion_usan_mcnemar_con_holm():
    gold = [MAND] * 12
    pred = {"A": [MAND] * 12, "B": [NO] * 12, "C": [MAND] * 11 + [NO]}
    peores, tabla = cmp.significativamente_peores_en_extraccion(gold, pred, {"A": 1.0, "B": 0.0, "C": 0.9})
    assert peores == {"B"}
    fila = tabla.set_index("brazo")
    assert fila.loc["B", "p"] == pytest.approx(2 / 4096) and fila.loc["B", "p_holm"] == pytest.approx(4 / 4096) and fila.loc["C", "p"] == 1.0
    assert cmp.significativamente_peores_en_extraccion(gold, {"A": pred["A"]}, {"A": 1.0})[0] == set()


def test_el_prototipo_es_el_de_mayor_f1_de_tipo_entre_los_no_peores_y_el_costo_desempata():
    ext = {"A": 0.90, "B": 0.95, "C": 0.80}
    tipo = {"A": 0.70, "B": 0.60, "C": 0.90}
    assert cmp.elegir_prototipo(ext, tipo, {"C"}) == "A"                      # C tiene el mejor tipo pero es peor en extracción
    assert cmp.elegir_prototipo(ext, tipo, set()) == "C"
    assert cmp.elegir_prototipo(ext, {"A": 0.7, "B": 0.7, "C": 0.1}, {"C"}, {"A": 5, "B": 2}) == "B"
    with pytest.raises(ValueError):
        cmp.elegir_prototipo(ext, tipo, {"A", "B", "C"})


# ------------------------------------------------------------------------------------------------- la familia prefijada
SEL = {"mejor_E_tipo": "E-robertalex", "mejor_R_tipo": "R-claude", "mejor_E_extraccion": "E-robertalex", "mejor_R_extraccion": "R-gpt", "mejor_E_B2": "E-robertalex", "mejor_R_B2": "R-claude"}
TODOS = ["B1", "B2", "B2-logreg", "Z-gpt", "Z-claude", "F-gpt", "F-claude", "R-gpt", "R-claude", "E-robertalex", "E-beto"]


def test_la_familia_completa_tiene_diez_contrastes_y_ninguno_de_few_shot():
    c, omitidos = cmp.familia_de_contrastes(TODOS, SEL)
    ids = [x["id"] for x in c]
    assert len(c) == 10 and omitidos == []
    assert {x["hipotesis"] for x in c} == {"H1", "H2", "H3", "mejor_vs_B2"} and sum(x["hipotesis"] == "H1" for x in c) == 6
    assert "H1:R-gpt_vs_Z-gpt" in ids and "H1:E-beto_vs_Z-claude" in ids and "MEJOR_E_vs_B2" in ids and "MEJOR_R_vs_B2" in ids and "MEJOR_vs_B2" not in ids
    criterio = {x["hipotesis"]: x["criterio"] for x in c}
    assert criterio == {"H1": "completo", "H2": "tipo", "H3": "extraccion", "mejor_vs_B2": "completo"}      # un criterio por contraste (autora, 2026-11-07)
    assert not any("F-" in x["a"] + x["b"] for x in c)


def test_un_brazo_ausente_omite_sus_contrastes_sin_sustituirlos():
    sin_beto = [b for b in TODOS if b != "E-beto"]
    c, omitidos = cmp.familia_de_contrastes(sin_beto, SEL)
    assert len(c) == 8 and {o["a"] for o in omitidos} == {"E-beto"} and all(o["motivo"] == "brazo ausente" for o in omitidos)
    c2, om2 = cmp.familia_de_contrastes(TODOS, {**SEL, "mejor_R_B2": "B2"})
    assert len(c2) == 9 and om2[0]["motivo"] == "los dos brazos son el mismo"
    c3, om3 = cmp.familia_de_contrastes(["B2", "Z-gpt"], {})
    assert c3 == [] and len(om3) >= 3


def test_h2_usa_el_acierto_de_tipo_solo_en_obligaciones_y_h3_el_de_extraccion():
    gold = [MAND] * 8 + [NO] * 8
    e = [MAND] * 8 + [NO] * 8                                                                  # E acierta todo
    rr = [si(("prohibicion", "operador"))] * 6 + [MAND] * 2 + [NO] * 8                          # R acierta es_obligacion siempre pero falla el tipo en 6 obligaciones
    sel = {"mejor_E_tipo": "E-robertalex", "mejor_R_tipo": "R-gpt", "mejor_E_extraccion": "E-robertalex", "mejor_R_extraccion": "R-gpt", "mejor_E_B2": None, "mejor_R_B2": None}
    contrastes, omitidos = cmp.familia_de_contrastes(["E-robertalex", "R-gpt"], sel)
    assert {c["hipotesis"]: c["criterio"] for c in contrastes} == {"H2": "tipo", "H3": "extraccion"} and any(o["id"] == "MEJOR_E_vs_B2" for o in omitidos) and any(o["id"] == "MEJOR_R_vs_B2" for o in omitidos)
    t = cmp.comparar_familia(gold, {"E-robertalex": e, "R-gpt": rr}, contrastes).set_index("hipotesis")
    assert t.loc["H2", "n"] == 8 and t.loc["H3", "n"] == 16                                     # H2 solo cuenta las obligaciones del gold
    assert (t.loc["H2", "b_a_acierta_b_falla"], t.loc["H2", "c_a_falla_b_acierta"]) == (6, 0)   # A = mejor E (acierta), B = mejor R (falla el tipo en 6)
    assert (t.loc["H3", "b_a_acierta_b_falla"], t.loc["H3", "c_a_falla_b_acierta"], t.loc["H3", "p"]) == (0, 0, 1.0)


def test_comparar_familia_aplica_holm_a_toda_la_familia():
    gold = _gold_no(20)
    pred = {"R-gpt": [NO] * 20, "Z-gpt": [MAND] * 8 + [NO] * 12, "B2": [MAND] * 4 + [NO] * 16}
    contrastes, _ = cmp.familia_de_contrastes(["R-gpt", "Z-gpt", "B2"], {"mejor_R_B2": "R-gpt"})
    t = cmp.comparar_familia(gold, pred, contrastes).set_index("id")
    assert set(t.index) == {"H1:R-gpt_vs_Z-gpt", "MEJOR_R_vs_B2"}
    assert t.loc["H1:R-gpt_vs_Z-gpt", "p"] == pytest.approx(2 / 256) and t.loc["MEJOR_R_vs_B2", "p"] == pytest.approx(2 / 16)
    assert t.loc["H1:R-gpt_vs_Z-gpt", "p_holm"] == pytest.approx(4 / 256) and t.loc["MEJOR_R_vs_B2", "p_holm"] == pytest.approx(0.125)
    assert t.loc["H1:R-gpt_vs_Z-gpt", "rechaza"] and t.loc["H1:R-gpt_vs_Z-gpt", "gana"] == "R-gpt"
    assert not t.loc["MEJOR_R_vs_B2", "rechaza"] and pd.isna(t.loc["MEJOR_R_vs_B2", "gana"])
    assert len(cmp.comparar_familia(gold, pred, [])) == 0


# ------------------------------------------------------------------------------------------------- avisos de validez
def test_el_aviso_de_ic_poco_fiable_aparece_con_menos_de_10_documentos():
    assert "9 documentos" in adv.aviso_ic(9) and "validation" in adv.aviso_ic(9)
    assert adv.aviso_ic(10) == "" and adv.aviso_ic(None) == "" and adv.ic_poco_fiable(9) and not adv.ic_poco_fiable(12)


def test_las_tablas_del_modulo_llevan_el_aviso_cuando_el_ic_es_por_documento_y_hay_pocos():
    gold = [MAND, MAND, NO, NO, MAND, NO]
    pred = [MAND, NO, NO, NO, MAND, MAND]
    docs = ["d1", "d1", "d2", "d2", "d3", "d3"]
    por_doc = m.evaluar_es_obligacion(gold, pred, docs, n_boot=20)
    assert por_doc.aviso.str.contains("3 documentos").all() and (m.evaluar_tipo(gold, pred, docs, n_boot=20).aviso != "").all()
    d = m.evaluar_destinatario(gold, pred, docs, n_boot=20)
    assert (d["f1"].aviso != "").all() and (d["similitud"].aviso != "").all()
    assert (m.evaluar_es_obligacion(gold, pred, n_boot=20).aviso == "").all()      # remuestreo simple: no hay conglomerados que avisar


def test_marcar_figura_estampa_el_aviso_solo_si_hace_falta():
    fig = plt.figure()
    assert adv.marcar_figura(fig, 9) and any("poco fiable" in t.get_text() for t in fig.texts)
    fig2 = plt.figure()
    assert adv.marcar_figura(fig2, 25) == "" and fig2.texts == []
    plt.close("all")


def test_el_desempate_a_igual_costo_sigue_el_orden_declarado_y_el_costo_sigue_mandando():
    m, c = {"E-beto": 0.9, "E-robertalex": 0.9}, {"E-beto": 0.0, "E-robertalex": 0.0}
    assert cmp.mejor_en(m, c) == "E-beto"                                                        # sin orden declarado: el alfabético de siempre
    assert cmp.mejor_en(m, c, desempate=("E-robertalex", "E-beto")) == "E-robertalex"            # con el orden declarado antes de ver resultados
    assert cmp.mejor_en(m, {"E-beto": 0.0, "E-robertalex": 1.0}, desempate=("E-robertalex", "E-beto")) == "E-beto"      # el costo manda sobre la preferencia
    assert cmp.mejor_en({"A": 0.8, "B": 0.9}, desempate=("A", "B")) == "B"                       # sin empate, no influye


def test_el_gold_si_sin_tipo_no_cuenta_en_tipo_y_en_completo_solo_cuenta_la_extraccion():
    sin_tipo = {"es_obligacion": "si", "pares": [], "sin_tipo": True}
    assert cmp.acierto(sin_tipo, MAND, "tipo") is None
    assert cmp.acierto(sin_tipo, MAND, "completo") is True and cmp.acierto(sin_tipo, NO, "completo") is False        # solo importa que la predicción diga «sí»
    assert cmp.acierto(sin_tipo, si(("prohibicion", "operador")), "completo") is True                                  # el tipo no se puede evaluar
    assert cmp.acierto(sin_tipo, MAND, "extraccion") is True and cmp.acierto(sin_tipo, NO, "extraccion") is False
