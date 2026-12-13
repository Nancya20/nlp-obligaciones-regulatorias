"""Muestreo de gold_ood: estratificado por jerarquía, tope por documento, determinista. Datos SINTÉTICOS."""
from __future__ import annotations

import pandas as pd

from src.sampling.muestreo_gold_ood import capacidad, hash_muestra, seleccionar


def _pool(docs=6, por_doc=30) -> pd.DataFrame:
    jerarquias = ["ley_organica", "ley_ordinaria", "reglamento"]
    filas = []
    for d in range(docs):
        j = jerarquias[d % 3]
        for k in range(por_doc):
            filas.append({"frag_id": f"d{d}-f{k:03d}", "doc_id": f"d{d}", "jerarquia": j, "texto": f"texto {d}-{k}"})
    return pd.DataFrame(filas)


def test_ningun_documento_supera_el_tope():
    m = seleccionar(_pool(docs=6, por_doc=30), n=100, tope=10, semilla=42)
    assert (m.groupby("doc_id").size() <= 10).all()
    assert m.frag_id.is_unique


def test_la_muestra_se_queda_corta_si_el_tope_no_alcanza():
    m = seleccionar(_pool(docs=3, por_doc=30), n=100, tope=10, semilla=42)
    assert len(m) == 30                                      # 3 docs x tope 10


def test_es_determinista_con_la_semilla_y_cambia_con_otra():
    a = seleccionar(_pool(docs=6, por_doc=30), n=60, tope=10, semilla=42)
    b = seleccionar(_pool(docs=6, por_doc=30), n=60, tope=10, semilla=42)
    c = seleccionar(_pool(docs=6, por_doc=30), n=60, tope=10, semilla=7)
    assert a.frag_id.tolist() == b.frag_id.tolist()
    assert set(a.frag_id) != set(c.frag_id)
    assert hash_muestra(a) == hash_muestra(b) != hash_muestra(c)


def test_las_tres_jerarquias_quedan_representadas():
    m = seleccionar(_pool(docs=6, por_doc=30), n=60, tope=10, semilla=42)
    assert set(m.jerarquia) == {"ley_organica", "ley_ordinaria", "reglamento"}


def test_capacidad_suma_min_tope_por_documento():
    assert capacidad(_pool(docs=6, por_doc=30), 10) == 60
    assert capacidad(_pool(docs=6, por_doc=5), 10) == 30
