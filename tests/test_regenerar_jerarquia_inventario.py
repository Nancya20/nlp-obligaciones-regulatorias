"""Regeneración de las columnas de jerarquía del inventario: DataFrame sintético, sin datos reales."""
import pandas as pd

from src.analysis.regenerar_jerarquia_inventario import regenerar


def _inv():
    return pd.DataFrame([
        {"doc_id": "a", "nombre": "ARCOTEL-2017-0056_RO965_2017-03-17.pdf", "tipo_documento": "norma", "jerarquia": "constitucion",
         "jerarquia_origen": "texto", "split": "train"},
        {"doc_id": "b", "nombre": "ARCOTEL-2018-0377_RO245_2018-05-21.pdf", "tipo_documento": "norma", "jerarquia": "resolucion",
         "jerarquia_origen": "texto", "split": "train"},
        {"doc_id": "c", "nombre": "LEY ORGANICA DE TELECOMUNICACIONES.pdf", "tipo_documento": "norma", "jerarquia": "ley_organica",
         "jerarquia_origen": "texto", "split": "train"},
        {"doc_id": "d", "nombre": "ARCOTEL-2017-1286_RO167_2018-01-24.pdf", "tipo_documento": "otro", "jerarquia": "indeterminada",
         "jerarquia_origen": "ninguna", "split": "test"},
        {"doc_id": None, "nombre": "x.xls", "tipo_documento": None, "jerarquia": None, "jerarquia_origen": None, "split": None},
    ])


def test_solo_cambia_la_resolucion_de_arcotel_mal_clasificada_por_el_texto():
    inv = _inv()
    nuevo = regenerar(inv)
    assert nuevo["jerarquia"].tolist()[:4] == ["resolucion", "resolucion", "ley_organica", "indeterminada"]
    assert nuevo["jerarquia_original"].tolist()[:4] == ["constitucion", "resolucion", "ley_organica", "indeterminada"]
    assert nuevo["jerarquia_origen"].tolist()[:4] == ["nombre_archivo", "texto", "texto", "ninguna"]


def test_jerarquia_corregida_es_el_valor_final_y_las_demas_columnas_no_cambian():
    inv = _inv()
    nuevo = regenerar(inv)
    assert (nuevo["jerarquia"].fillna("") == nuevo["jerarquia_corregida"].fillna("")).all()
    resto = [c for c in inv.columns if c not in ("jerarquia", "jerarquia_origen")]
    assert nuevo[resto].equals(inv[resto])


def test_las_filas_sin_documento_quedan_igual():
    nuevo = regenerar(_inv())
    assert pd.isna(nuevo.loc[4, "jerarquia"]) and pd.isna(nuevo.loc[4, "jerarquia_original"])
