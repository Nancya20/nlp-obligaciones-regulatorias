"""Cierre real de los propósitos del guardián por fases terminadas (2026-11-22): una prueba por cada propósito cerrado; solo quedan abiertos analisis_post_eval y registro_tardio."""
import re
from pathlib import Path

import pytest

from src import guard

NUEVOS = ("eval_final", "fase1_inventario", "fase2_muestreo", "fase6_dataset", "piloto_acuerdo", "gold_paquetes", "gold_control_formato", "gold_acuerdo", "post_corte_dedup", "gold_experto")
ANTERIORES = ("analisis_errores_texto", "diagnostico_camino_postcorte", "diagnostico_postcorte_texto")
ABIERTOS = {"analisis_post_eval", "registro_tardio"}


def _log():
    return Path(guard.RUTA_LOG).read_text(encoding="utf-8") if Path(guard.RUTA_LOG).exists() else ""


@pytest.mark.cierres_reales
@pytest.mark.parametrize("proposito", NUEVOS)
def test_el_proposito_de_una_fase_terminada_esta_cerrado_con_fecha_y_hora_y_se_rechaza(proposito):
    fecha = guard.PROPOSITOS_CERRADOS[proposito]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", fecha) and fecha.startswith("2026-11-22")
    for gold in (True, False):
        with pytest.raises(guard.TestAccessError, match=f"propósito cerrado el {re.escape(fecha)}"):
            guard.autorizar_test("intento de reabrir un propósito cerrado", proposito, gold=gold)
    assert f"\tDENEGADO\t{proposito}\t" in _log() and f"\tOK\t{proposito}\t" not in _log()


@pytest.mark.cierres_reales
def test_solo_quedan_abiertos_analisis_post_eval_y_registro_tardio_y_se_aceptan():
    todos = guard.PROPOSITOS_CANDIDATOS | guard.PROPOSITOS_GOLD
    assert todos - set(guard.PROPOSITOS_CERRADOS) == ABIERTOS
    guard.autorizar_test("lectura de errores de la investigadora (solo etiquetas)", "analisis_post_eval", gold=True)
    guard.autorizar_test("constancia de una lectura fuera del guardián", "registro_tardio")
    assert "\tOK\tanalisis_post_eval\t" in _log() and "\tOK\tregistro_tardio\t" in _log()


@pytest.mark.cierres_reales
def test_los_trece_cerrados_estan_documentados_en_el_guardian_con_su_fecha():
    cerrados = set(NUEVOS) | set(ANTERIORES)
    assert set(guard.PROPOSITOS_CERRADOS) == cerrados
    for p in cerrados:
        assert f"`{p}`" in guard.__doc__ or p in guard.__doc__
    assert "Quedan ABIERTOS solo `analisis_post_eval`" in guard.__doc__ and "`registro_tardio`" in guard.__doc__


def test_las_pruebas_sinteticas_corren_con_los_cierres_aislados_y_pueden_ejercitar_esos_caminos():
    assert guard.PROPOSITOS_CERRADOS == {}                      # tests/conftest.py: solo las pruebas con la marca `cierres_reales` ven los cierres reales
    guard.autorizar_test("puerta 3 sintética", "eval_final", gold=True)
    guard.autorizar_test("fase sintética", "fase1_inventario")
    assert "\tOK\teval_final\t" in _log()
