"""Propagación de la jerarquía corregida a los fragmentos: DataFrame sintético."""
import pandas as pd
import pytest

from src.analysis.regenerar_jerarquia_fragmentos import forma_acto_corregida


def _inv(**sobre):
    base = {"jerarquia_original": "ley_organica", "jerarquia_corregida": "resolucion", "forma_acto": "ley", "origen": "documentacion_local",
            "menciona_norma_tecnica": True, "tipo_documento": "norma", "alcance_acto": "general"}
    base.update(sobre)
    return pd.DataFrame([base], index=["d1"])


def test_un_documento_local_pasa_de_ley_a_norma_tecnica_si_no_cambia_el_acto_normativo():
    assert forma_acto_corregida(_inv()).tolist() == ["norma_tecnica"]


def test_un_documento_del_sitio_de_arcotel_conserva_su_forma_de_acto():
    # run_fase1 la fija por origen (resolución o norma técnica); la regeneración no la toca
    assert forma_acto_corregida(_inv(origen="scraping_arcotel", forma_acto="resolucion")).tolist() == ["resolucion"]


def test_sin_cambio_de_jerarquia_no_se_toca_la_forma_de_acto():
    assert forma_acto_corregida(_inv(jerarquia_original="resolucion", forma_acto="norma_tecnica")).tolist() == ["norma_tecnica"]


def test_si_el_cambio_alterara_acto_normativo_se_aborta():
    with pytest.raises(SystemExit, match="acto_normativo"):
        forma_acto_corregida(_inv(alcance_acto="individual"))
