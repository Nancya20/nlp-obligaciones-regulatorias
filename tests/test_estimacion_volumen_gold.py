"""Estimación del volumen del gold: propiedades del cálculo, sin datos reales."""
from src.analysis.estimacion_volumen_gold import (ESCENARIOS, HEUR_PROHIBICION_EN_POOL_TEST, HEUR_TELECOM_200,
                                                  obligaciones_telecom, positivos_necesarios, semiancho_f1)


def test_el_semiancho_baja_con_mas_positivos_y_con_mejor_f1():
    assert semiancho_f1(30, 0.8) > semiancho_f1(100, 0.8) > semiancho_f1(300, 0.8)
    assert semiancho_f1(50, 0.7) > semiancho_f1(50, 0.9)


def test_positivos_necesarios_crece_cuando_el_f1_esperado_baja_y_con_el_efecto_de_diseno():
    p9, p8, p6 = positivos_necesarios(0.9), positivos_necesarios(0.8), positivos_necesarios(0.6)
    assert p9 < p8 < p6
    assert 60 <= p9 <= 95 and 110 <= p8 <= 160                       # órdenes de magnitud documentados (75 y 135)
    assert positivos_necesarios(0.8, deff=2.0) >= 2 * p8 - 1
    assert semiancho_f1(p8, 0.8) <= 0.055


def test_obligaciones_esperadas_son_coherentes_con_los_escenarios():
    tot = {n: obligaciones_telecom(p, m) for n, (p, m) in ESCENARIOS.items()}
    assert tot["bajo"]["total"] < tot["central"]["total"] < tot["alto"]["total"]
    for r in tot.values():
        assert abs(r["total"] - sum(r["por_tipo"].values())) < 1e-9
        assert set(r["por_tipo"]) == {"mandato", "prohibición", "habilitación"}
        assert r["total"] <= sum(HEUR_TELECOM_200.values())
    assert round(tot["central"]["total"]) == 113


def test_la_prohibicion_esta_acotada_por_el_pool_de_test():
    # con ≈30 casos el semiancho a F1 = 0,8 no baja de ±0,10: ±0,05 es inalcanzable en el período de test
    assert semiancho_f1(HEUR_PROHIBICION_EN_POOL_TEST, 0.8) > 0.10
