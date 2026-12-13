"""Opción de versión de salida (corpus v2): sin la variable de entorno todo queda como siempre."""
from pathlib import Path

from src.dataset import materializar_dataset as M
from src.run_fase1 import _rutas

RAIZ = Path("/repo")


def test_sin_version_las_rutas_son_las_de_siempre(monkeypatch):
    monkeypatch.delenv("NLP_SALIDA_VERSION", raising=False)
    interim, rep, base = _rutas({"_raiz": RAIZ})
    assert (interim, rep, base) == (RAIZ / "data" / "interim", RAIZ / "reports", RAIZ / "data" / "interim")
    assert M._interim(RAIZ) == RAIZ / "data" / "interim" and M._reportes(RAIZ) == RAIZ / "reports"


def test_con_version_las_salidas_van_a_directorios_nuevos_y_la_cache_se_lee_de_la_version_actual(monkeypatch):
    monkeypatch.setenv("NLP_SALIDA_VERSION", "v2")
    interim, rep, base = _rutas({"_raiz": RAIZ})
    assert interim == RAIZ / "data" / "interim_v2" and rep == RAIZ / "reports_v2"
    assert base == RAIZ / "data" / "interim"                      # caché de extracción y de OCR: de solo lectura, direccionada por hash
    assert M._interim(RAIZ) == RAIZ / "data" / "interim_v2" and M._reportes(RAIZ) == RAIZ / "reports_v2"


def test_una_version_vacia_equivale_a_ninguna(monkeypatch):
    monkeypatch.setenv("NLP_SALIDA_VERSION", "  ")
    assert _rutas({"_raiz": RAIZ})[0] == RAIZ / "data" / "interim"


def test_los_splits_se_congelan_por_sha256_y_las_diferencias_quedan_registradas(tmp_path, monkeypatch):
    import pandas as pd
    from src.run_fase1 import congelar_splits
    v1 = pd.DataFrame({"doc_id": ["a", "b", "c"], "sha256": ["s1", "s2", "s3"], "split": ["test", "train", None]})
    v1.to_parquet(tmp_path / "inv_v1.parquet")
    docs = pd.DataFrame({"doc_id": ["a2", "b2", "c2", "d2"], "nombre": list("wxyz"), "sha256": ["s1", "s2", "s3", "s4"],
                         "split": ["aux_train", "train", "val", "val"]})
    monkeypatch.setenv("NLP_SPLITS_CONGELADOS_DE", str(tmp_path / "inv_v1.parquet"))
    rep = tmp_path / "rep"
    rep.mkdir()
    out = congelar_splits(docs.copy(), rep)
    assert out.split.tolist() == ["test", "train", "val", "val"]         # a: congelado; b: igual; c: v1 sin split, queda el calculado; d: documento nuevo
    reg = pd.read_csv(rep / "splits_congelados_diferencias.csv")
    assert reg.to_dict("records") == [{"doc_id": "a2", "nombre": "w", "split_calculado_en_v2": "aux_train", "split_congelado_de_v1": "test"}]


def test_sin_la_variable_los_splits_no_se_tocan(tmp_path, monkeypatch):
    import pandas as pd
    from src.run_fase1 import congelar_splits
    monkeypatch.delenv("NLP_SPLITS_CONGELADOS_DE", raising=False)
    docs = pd.DataFrame({"doc_id": ["a"], "sha256": ["s"], "split": ["val"]})
    assert congelar_splits(docs.copy(), tmp_path).split.tolist() == ["val"]


def test_nlp_config_apunta_a_otra_configuracion(monkeypatch, tmp_path):
    from src.config import cargar
    otra = tmp_path / "otra.yaml"
    otra.write_text("semilla: 7\n", encoding="utf-8")
    monkeypatch.delenv("NLP_CONFIG", raising=False)
    assert cargar()["semilla"] == 42
    monkeypatch.setenv("NLP_CONFIG", str(otra))
    assert cargar()["semilla"] == 7                                       # variable de entorno
    assert cargar(tmp_path / "otra.yaml")["semilla"] == 7                 # la ruta explícita manda
    assert cargar(None)["semilla"] == 7


def test_la_muestra_remapeada_no_usa_el_texto_en_blanco_de_test():
    """Regresión: `texto` de los fragmentos de test está en blanco (NaN) en fragmentos.parquet; comparar `str(texto)` emparejaba todo con 'nan'."""
    import re
    from pathlib import Path
    src = Path("src/analysis/remapear_muestra_v2.py").read_text(encoding="utf-8")
    assert "H(t1)" in src and "str(t)" not in src and re.search(r"assert \(vis\.t == vis\.texto\)\.all\(\)", src)
