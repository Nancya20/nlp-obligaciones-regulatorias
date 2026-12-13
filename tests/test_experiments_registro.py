"""Registro de experimentos: experiment_id, code_hash (vía snapshot sin git), model_id/prompt_version/dataset_version obligatorios."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.experiments.registro import listar_experimentos, nuevo_experimento


def _proyecto(tmp_path: Path) -> Path:
    raiz = tmp_path / "proy"
    (raiz / "src").mkdir(parents=True)
    (raiz / "src" / "config.py").write_text("X = 1\n", encoding="utf-8")
    return raiz


def test_registra_un_experimento_con_los_cuatro_campos_obligatorios(tmp_path):
    raiz = _proyecto(tmp_path)
    m = nuevo_experimento("baseline-tfidf-v1", "extraction_v1", "dataset_v1", raiz=raiz)
    assert m["model_id"] == "baseline-tfidf-v1" and m["prompt_version"] == "extraction_v1" and m["dataset_version"] == "dataset_v1"
    assert len(m["code_hash"]) == 64
    assert m["experiment_id"].startswith("exp_")
    carpeta = raiz / "experiments" / m["experiment_id"]
    assert (carpeta / "manifest.json").exists() and (carpeta / "code_snapshot.zip").exists()


def test_dos_experimentos_con_el_mismo_codigo_comparten_code_hash_pero_no_experiment_id(tmp_path):
    raiz = _proyecto(tmp_path)
    a = nuevo_experimento("m1", "p1", "d1", raiz=raiz)
    b = nuevo_experimento("m2", "p2", "d1", raiz=raiz)
    assert a["code_hash"] == b["code_hash"]
    assert a["experiment_id"] != b["experiment_id"]


def test_campo_obligatorio_vacio_lanza_value_error(tmp_path):
    raiz = _proyecto(tmp_path)
    with pytest.raises(ValueError):
        nuevo_experimento("", "p1", "d1", raiz=raiz)


def test_metadata_es_libre_y_no_reemplaza_los_campos_obligatorios(tmp_path):
    raiz = _proyecto(tmp_path)
    m = nuevo_experimento("m1", "p1", "d1", metadata={"split": "val", "f1_macro": 0.71}, raiz=raiz)
    assert m["metadata"] == {"split": "val", "f1_macro": 0.71}
    assert set(m) >= {"experiment_id", "fecha", "code_hash", "model_id", "prompt_version", "dataset_version", "metadata"}


def test_listar_experimentos_devuelve_todos_en_orden_de_creacion(tmp_path):
    raiz = _proyecto(tmp_path)
    assert listar_experimentos(raiz=raiz) == []
    a = nuevo_experimento("m1", "p1", "d1", raiz=raiz)
    b = nuevo_experimento("m2", "p2", "d2", raiz=raiz)
    listados = listar_experimentos(raiz=raiz)
    assert [x["experiment_id"] for x in listados] == [a["experiment_id"], b["experiment_id"]]
