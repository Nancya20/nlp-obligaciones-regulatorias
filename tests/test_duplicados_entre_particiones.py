"""Casi-duplicados de documento completo entre particiones: solo reporta pares en particiones DISTINTAS, con el
Jaccard real. Datos SINTÉTICOS."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.analysis.duplicados_entre_particiones import detectar

_TEXTO_A = ("Artículo primero. Los prestadores de servicios de telecomunicaciones deberán reportar sus "
           "indicadores de calidad de manera trimestral a la autoridad de control del sector.")
_TEXTO_B = ("Articulo primero. Los prestadores de servicios de telecomunicaciones deberan reportar sus "
           "indicadores de calidad de manera trimestral a la autoridad de control del sector.")   # sin tildes: casi idéntico
_TEXTO_DISTINTO = "Se prohíbe la venta ambulante de productos alimenticios en el perímetro del mercado municipal."


def _escribir(tmp_path: Path, contenidos: dict[str, str]) -> Path:
    d = tmp_path / "textos"
    d.mkdir()
    for doc_id, texto in contenidos.items():
        (d / f"{doc_id}.txt").write_text(texto, encoding="utf-8")
    return d


def _docs(filas: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(filas)


def test_detecta_un_par_casi_duplicado_entre_particiones_distintas(tmp_path):
    dir_textos = _escribir(tmp_path, {"d1": _TEXTO_A, "d2": _TEXTO_B, "d3": _TEXTO_DISTINTO})
    docs = _docs([{"doc_id": "d1", "nombre": "a.pdf", "split": "gold_ood", "dominio": "general"},
                 {"doc_id": "d2", "nombre": "b.pdf", "split": "aux_train", "dominio": "general"},
                 {"doc_id": "d3", "nombre": "c.pdf", "split": "train", "dominio": "general"}])
    pares = detectar(docs, dir_textos)
    assert len(pares) == 1
    fila = pares.iloc[0]
    assert {fila.doc_a, fila.doc_b} == {"a.pdf", "b.pdf"}
    assert fila.jaccard >= 0.85
    assert fila.cruza_a_test_o_gold_ood == True


def test_no_reporta_pares_dentro_de_la_misma_particion(tmp_path):
    dir_textos = _escribir(tmp_path, {"d1": _TEXTO_A, "d2": _TEXTO_B})
    docs = _docs([{"doc_id": "d1", "nombre": "a.pdf", "split": "aux_train", "dominio": "general"},
                 {"doc_id": "d2", "nombre": "b.pdf", "split": "aux_train", "dominio": "general"}])
    pares = detectar(docs, dir_textos)
    assert len(pares) == 0


def test_prioriza_test_como_particion_a_en_el_par(tmp_path):
    dir_textos = _escribir(tmp_path, {"d1": _TEXTO_A, "d2": _TEXTO_B})
    docs = _docs([{"doc_id": "d1", "nombre": "en_train.pdf", "split": "train", "dominio": "telecom"},
                 {"doc_id": "d2", "nombre": "en_test.pdf", "split": "test", "dominio": "telecom"}])
    pares = detectar(docs, dir_textos)
    assert len(pares) == 1
    assert pares.iloc[0].particion_a == "test" and pares.iloc[0].doc_a == "en_test.pdf"


def test_textos_sin_relacion_no_se_reportan(tmp_path):
    dir_textos = _escribir(tmp_path, {"d1": _TEXTO_A, "d2": _TEXTO_DISTINTO})
    docs = _docs([{"doc_id": "d1", "nombre": "a.pdf", "split": "test", "dominio": "telecom"},
                 {"doc_id": "d2", "nombre": "b.pdf", "split": "train", "dominio": "telecom"}])
    pares = detectar(docs, dir_textos)
    assert len(pares) == 0
