"""Propósito `analisis_errores_texto` del guardián (2026-11-22) y mecanismo de propósitos cerrados. SINTÉTICO (el log lo redirige tests/conftest.py)."""
from pathlib import Path

import pytest

from src import guard


def _log():
    return Path(guard.RUTA_LOG).read_text(encoding="utf-8") if Path(guard.RUTA_LOG).exists() else ""


def test_el_proposito_especifico_esta_permitido_con_gold_y_queda_en_el_log(monkeypatch):
    monkeypatch.delitem(guard.PROPOSITOS_CERRADOS, "analisis_errores_texto", raising=False)           # cerrado desde el 2026-11-22: aquí se simula abierto
    guard.autorizar_test("lectura de errores con texto", "analisis_errores_texto", gold=True)
    assert "\tOK\tanalisis_errores_texto\t" in _log()
    assert "analisis_errores_texto" in guard.PROPOSITOS_GOLD


def test_la_excepcion_dentro_de_analisis_post_eval_se_revirtio_y_el_proposito_nuevo_esta_documentado():
    d = guard.__doc__
    assert "salvo UNA excepción" not in d and "no sirve para leer texto de test." in d
    assert "- analisis_errores_texto:" in d and "PROPOSITOS_CERRADOS" in d and "nunca texto" in d


def test_un_proposito_cerrado_se_rechaza_con_la_fecha_y_hora_y_queda_denegado_en_el_log(monkeypatch):
    monkeypatch.setitem(guard.PROPOSITOS_CERRADOS, "analisis_errores_texto", "2026-11-22 12:34")
    with pytest.raises(guard.TestAccessError, match="propósito cerrado el 2026-11-22 12:34"):
        guard.autorizar_test("lectura de errores con texto", "analisis_errores_texto", gold=True)
    assert "\tDENEGADO\tanalisis_errores_texto\t" in _log()


def test_cerrar_un_proposito_no_afecta_a_los_demas(monkeypatch):
    monkeypatch.setitem(guard.PROPOSITOS_CERRADOS, "analisis_errores_texto", "2026-11-22 12:34")
    guard.autorizar_test("etiquetas", "analisis_post_eval", gold=True)
    guard.autorizar_test("puerta 3", "eval_final", gold=True)


def test_ningun_otro_proposito_puede_leer_texto_con_gold():
    with pytest.raises(guard.TestAccessError):
        guard.autorizar_test("texto de test", "exploracion_errores", gold=True)


# ---------------------------------------------------------------- cierre real de los tres propósitos (2026-11-22)
import re

CERRADOS = ("analisis_errores_texto", "diagnostico_camino_postcorte", "diagnostico_postcorte_texto")


@pytest.mark.cierres_reales
@pytest.mark.parametrize("proposito", CERRADOS)
def test_el_proposito_esta_cerrado_con_fecha_y_hora_y_se_rechaza_con_y_sin_gold(proposito):
    fecha = guard.PROPOSITOS_CERRADOS[proposito]
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", fecha)
    for gold in (True, False):
        with pytest.raises(guard.TestAccessError, match=f"propósito cerrado el {re.escape(fecha)}"):
            guard.autorizar_test("intento de reabrir un propósito cerrado", proposito, gold=gold)
    assert f"\tDENEGADO\t{proposito}\t" in _log()


def test_los_propositos_cerrados_estan_documentados_en_el_guardian():
    for p in CERRADOS:
        assert p in guard.__doc__
    assert "Propósitos CERRADOS" in guard.__doc__ and "propósito cerrado el <fecha y hora>" in guard.__doc__


def test_ningun_codigo_vigente_usa_los_propositos_cerrados_fuera_de_sus_modulos():
    raiz = Path(guard.RAIZ)
    permitidos = {"src/guard.py", "src/evaluacion/diagnostico_camino_postcorte.py", "src/evaluacion/diagnostico_normalizacion.py", "src/evaluacion/errores_lectura.py"}
    usos = []
    for carpeta in ("src", "tools", "paper", "paper_usfq"):
        for ruta in (raiz / carpeta).rglob("*.py"):
            rel = ruta.relative_to(raiz).as_posix()
            texto = ruta.read_text(encoding="utf-8", errors="ignore")
            if rel not in permitidos and any(f'"{p}"' in texto or f"'{p}'" in texto for p in CERRADOS):      # el propósito como cadena exacta (un archivo .json con ese nombre no es un uso)
                usos.append(rel)
    assert usos == []
