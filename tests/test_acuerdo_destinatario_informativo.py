"""El umbral κ ≥ 0,70 decide sobre es_obligacion y tipo; el destinatario solo se informa (decisión del tutor). Datos SINTÉTICOS."""
from __future__ import annotations


import pytest

from src.agreement.acuerdo import NOTA_DESTINATARIO, acuerdo_dos_pasos, informe_acuerdo_dos_pasos

ANOT = ("A", "B", "C")


def _todos(valor_por_unidad: dict[str, tuple]) -> dict:
    return {u: dict(zip(ANOT, v)) for u, v in valor_por_unidad.items()}


def _datos(dest_c):
    """Cuatro obligaciones acordadas por los tres en es_obligacion y tipo; dos que no son obligación. `dest_c`: destinatarios del anotador C."""
    es = _todos({**{f"u{i}": ("si",) * 3 for i in range(1, 5)}, "u5": ("no",) * 3, "u6": ("no",) * 3})
    tipo = _todos({"u1": ("mandato",) * 3, "u2": ("prohibicion",) * 3, "u3": ("mandato",) * 3, "u4": ("prohibicion",) * 3})
    base = [{"operador"}, {"regulador"}, {"operador"}, {"regulador"}]
    dest = {f"u{i + 1}": {"A": base[i], "B": base[i], "C": dest_c[i]} for i in range(4)}
    return es, tipo, dest


def test_el_destinatario_no_decide_aunque_su_acuerdo_sea_pesimo():
    es, tipo, dest = _datos([{"regulador"}, {"operador"}, {"regulador"}, {"operador"}])       # C discrepa siempre
    r = acuerdo_dos_pasos(es, tipo, dest)
    assert r["ejes_que_deciden"] == ["es_obligacion", "tipo"] and set(r["kappa_de_fleiss"]) == {"es_obligacion", "tipo"}
    assert r["por_debajo_del_umbral"] == [] and r["requiere_segunda_ronda"] is False
    info = r["destinatario_informativo"]
    assert info["veredicto"] is None and info["nota"] == NOTA_DESTINATARIO == "A decidir con el tutor si el destinatario decide en el gold."
    assert info["fleiss_conjunto_exacto"]["kappa"] < 0.70                                    # se informa el valor, sin consecuencias
    assert info["alpha_masi"]["alpha"] < 0.70


def test_cohen_por_pareja_marca_los_casos_bajo_0_70_en_los_tres_ejes():
    es, tipo, dest = _datos([{"regulador"}, {"operador"}, {"regulador"}, {"operador"}])
    c = acuerdo_dos_pasos(es, tipo, dest)["cohen_por_pareja"]
    assert set(c) == {"es_obligacion", "tipo", "destinatario"}
    d = c["destinatario"].set_index(["anotador_1", "anotador_2"])
    assert d.loc[("A", "B"), "kappa"] == pytest.approx(1.0) and not d.loc[("A", "B"), "bajo_umbral"]
    assert d.loc[("A", "C"), "kappa"] == pytest.approx(-1.0) and d.loc[("A", "C"), "bajo_umbral"]
    assert d.loc[("B", "C"), "bajo_umbral"]
    assert not c["tipo"].bajo_umbral.any() and not c["es_obligacion"].bajo_umbral.any()


def test_con_acuerdo_perfecto_en_destinatario_todo_sale_en_uno_sin_marcas():
    es, tipo, dest = _datos([{"operador"}, {"regulador"}, {"operador"}, {"regulador"}])
    r = acuerdo_dos_pasos(es, tipo, dest)
    info = r["destinatario_informativo"]
    assert info["fleiss_conjunto_exacto"]["kappa"] == pytest.approx(1.0) and info["alpha_masi"]["alpha"] == pytest.approx(1.0)
    assert not r["cohen_por_pareja"]["destinatario"].bajo_umbral.any()


def test_el_vacio_es_una_categoria_en_el_destinatario_informativo():
    es, tipo, dest = _datos([{"operador"}, {"regulador"}, {"operador"}, {"regulador"}])
    for u in dest:
        dest[u]["C"] = None if u == "u1" else dest[u]["C"]                                    # C deja vacío el destinatario de u1
    r = acuerdo_dos_pasos(es, tipo, dest)
    assert r["destinatario_informativo"]["fleiss_conjunto_exacto"]["kappa"] < 1.0


def test_un_kappa_de_tipo_bajo_si_decide_la_segunda_ronda():
    es, tipo, dest = _datos([{"operador"}, {"regulador"}, {"operador"}, {"regulador"}])
    tipo["u1"], tipo["u2"] = dict(zip(ANOT, ("mandato", "prohibicion", "mandato"))), dict(zip(ANOT, ("prohibicion", "mandato", "prohibicion")))
    r = acuerdo_dos_pasos(es, tipo, dest)
    assert r["por_debajo_del_umbral"] == ["tipo"] and r["requiere_segunda_ronda"] is True


def test_el_informe_resume_los_ejes_que_deciden_y_deja_la_nota_del_destinatario():
    es, tipo, dest = _datos([{"regulador"}, {"operador"}, {"regulador"}, {"operador"}])
    texto = informe_acuerdo_dos_pasos(acuerdo_dos_pasos(es, tipo, dest))
    assert "Deciden: es_obligacion, tipo" in texto and "sin veredicto" in texto and "← BAJO" in texto
    assert texto.rstrip().endswith("Nota: A decidir con el tutor si el destinatario decide en el gold.")
