import json

import numpy as np
import pytest

from src.eval.perturbacion import (caida_diferencial, caida_pareada, cargar_conjunto, mcnemar_exacto,
                                   similitud, verificar_parafrasis)
from src.guard import TestAccessError

ORIG = "Los prestadores deberán reportar a la ARCOTEL sus indicadores de calidad en un plazo de 30 días."


def test_parafrasis_buena_pasa_y_cambia_la_superficie():
    par = "Cada prestador está obligado a informar a la ARCOTEL, dentro de 30 días, los indicadores de calidad de su servicio."
    v = verificar_parafrasis(ORIG, par)
    assert v["aprobada_auto"], v


def test_parafrasis_que_cambia_una_cifra_o_una_sigla_se_rechaza():
    assert not verificar_parafrasis(ORIG, ORIG.replace("30", "15").replace("reportar", "informar"))["numeros_conservados"]
    assert not verificar_parafrasis(ORIG, "Cada prestador está obligado a informar a la Agencia, dentro de 30 días, sus indicadores.")["siglas_conservadas"]


def test_copia_literal_no_es_reescritura():
    assert similitud(ORIG, ORIG) == 1.0
    assert not verificar_parafrasis(ORIG, ORIG)["reescritura_real"]


def test_caida_nula_si_las_predicciones_no_cambian():
    y = np.array(["OBLIGACION", "PROHIBICION", "PERMISO", "NINGUNA"] * 25)
    r = caida_pareada(y, y, y, ["OBLIGACION", "PROHIBICION", "PERMISO", "NINGUNA"], n_boot=200)
    assert r["caida_macro_f1"] == 0 and r["mcnemar"]["p"] == 1.0 and r["ic95"][0] <= 0 <= r["ic95"][1]


def test_caida_grande_si_el_parafraseado_falla_y_mcnemar_lo_detecta():
    clases = ["OBLIGACION", "PROHIBICION", "PERMISO", "NINGUNA"]
    y = np.array(clases * 25)
    par = np.array(["NINGUNA"] * len(y))
    r = caida_pareada(y, y, par, clases, n_boot=200)
    assert r["caida_macro_f1"] > 0.5 and r["ic95"][0] > 0 and r["mcnemar"]["p"] < 0.001


def test_mcnemar_exacto_conocido():
    o = [True] * 10 + [False] * 0
    p = [False] * 8 + [True] * 2          # b=8, c=0 -> p = 2 * (1/2)^8
    assert mcnemar_exacto(o, p)["p"] == pytest.approx(2 / 2 ** 8)


def test_diferencia_de_caidas_positiva_si_solo_el_llm_cae():
    clases = ["A", "B"]
    y = np.array(clases * 50)
    r = caida_diferencial(y, y, np.array(["A"] * 100), y, y, clases, n_boot=200)
    assert r["diferencia_de_caidas"] > 0.3 and r["ic95"][0] > 0


def test_el_gold_solo_se_abre_desde_la_evaluacion_final(tmp_path):
    gold, par = tmp_path / "gold.jsonl", tmp_path / "par.jsonl"
    gold.write_text(json.dumps({"frag_id": "f1", "texto": ORIG, "etiqueta": "OBLIGACION"}) + "\n", encoding="utf-8")
    par.write_text(json.dumps({"frag_id": "f1", "parafrasis": "Cada prestador está obligado a informar a la ARCOTEL, dentro de 30 días, "
                               "los indicadores de calidad de su servicio.", "revision_humana": {"revisores": ["a", "b"], "preserva_etiqueta": True}}) + "\n",
                   encoding="utf-8")
    with pytest.raises(TestAccessError):
        cargar_conjunto(par, gold, "desarrollo")
    conjunto = cargar_conjunto(par, gold, "eval_final")
    assert len(conjunto) == 1 and conjunto[0]["texto_original"] == ORIG and conjunto[0]["etiqueta"] == "OBLIGACION"
