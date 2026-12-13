"""Snapshot de código por experimento (sin git): code_hash determinista, exclusiones y reutilización de zips por hash."""
from __future__ import annotations

import zipfile
from pathlib import Path

from src.reproducibility.snapshot import calcular_code_hash, guardar_zip, listar_archivos_codigo, registrar_snapshot


def _proyecto(tmp_path: Path, nombre: str = "proy") -> Path:
    # newline="": evita que Windows traduzca \n a \r\n al escribir (los tests comparan bytes exactos).
    raiz = tmp_path / nombre
    (raiz / "src").mkdir(parents=True)
    (raiz / "src" / "config.py").write_text("X = 1\n", encoding="utf-8", newline="")
    (raiz / "config.yaml").write_text("semilla: 42\n", encoding="utf-8", newline="")
    (raiz / "requirements.txt").write_text("pandas==3.0.0\n", encoding="utf-8", newline="")
    return raiz


def test_el_hash_es_determinista_y_no_depende_del_orden_de_creacion(tmp_path):
    a, b = _proyecto(tmp_path, "a"), _proyecto(tmp_path, "b")
    assert calcular_code_hash(a) == calcular_code_hash(b)


def test_cambiar_el_contenido_de_un_archivo_de_codigo_cambia_el_hash(tmp_path):
    raiz = _proyecto(tmp_path)
    h1 = calcular_code_hash(raiz)
    (raiz / "src" / "config.py").write_text("X = 2\n", encoding="utf-8")
    assert calcular_code_hash(raiz) != h1


def test_renombrar_un_archivo_con_el_mismo_contenido_cambia_el_hash(tmp_path):
    raiz = _proyecto(tmp_path)
    h1 = calcular_code_hash(raiz)
    contenido = (raiz / "src" / "config.py").read_bytes()
    (raiz / "src" / "config.py").unlink()
    (raiz / "src" / "otro.py").write_bytes(contenido)
    assert calcular_code_hash(raiz) != h1                       # la ruta es parte de lo que se hashea, no solo el contenido


def test_datos_env_y_directorios_excluidos_no_afectan_el_hash(tmp_path):
    raiz = _proyecto(tmp_path)
    h1 = calcular_code_hash(raiz)
    (raiz / ".env").write_text("SECRET=x\n", encoding="utf-8")
    (raiz / "data").mkdir()
    (raiz / "data" / "grande.parquet").write_bytes(b"\x00" * 100)
    (raiz / "src" / "__pycache__").mkdir()
    (raiz / "src" / "__pycache__" / "config.cpython-311.pyc").write_bytes(b"\x00")
    (raiz / "reports").mkdir()
    (raiz / "reports" / "informe.md").write_text("# informe\n", encoding="utf-8")
    (raiz / "config_secrets.yaml").write_text("api_key: x\n", encoding="utf-8")   # extensión de código, pero nombre sensible
    assert calcular_code_hash(raiz) == h1


def test_un_pdf_no_entra_aunque_este_junto_al_codigo(tmp_path):
    raiz = _proyecto(tmp_path)
    (raiz / "norma.pdf").write_bytes(b"%PDF-1.4")
    rutas = {p.as_posix() for p in listar_archivos_codigo(raiz)}
    assert "norma.pdf" not in rutas
    assert {"src/config.py", "config.yaml", "requirements.txt"} <= rutas


def test_guardar_zip_contiene_exactamente_los_archivos_elegibles(tmp_path):
    raiz = _proyecto(tmp_path)
    destino = tmp_path / "snap.zip"
    guardar_zip(raiz, destino, listar_archivos_codigo(raiz))
    with zipfile.ZipFile(destino) as zf:
        assert set(zf.namelist()) == {"src/config.py", "config.yaml", "requirements.txt"}
        assert zf.read("config.yaml") == b"semilla: 42\n"


def test_registrar_snapshot_reutiliza_el_zip_cuando_el_hash_coincide(tmp_path):
    raiz = _proyecto(tmp_path)
    experimentos = tmp_path / "experiments"
    r1 = registrar_snapshot(raiz, experimentos / "exp_1")
    r2 = registrar_snapshot(raiz, experimentos / "exp_2")
    assert r1["code_hash"] == r2["code_hash"]
    assert r1["reutilizado"] is False and r2["reutilizado"] is True
    assert Path(r1["code_snapshot"]).exists() and Path(r2["code_snapshot"]).exists()
    assert Path(r1["code_snapshot"]).read_bytes() == Path(r2["code_snapshot"]).read_bytes()
    assert (experimentos / "_snapshots" / f"{r1['code_hash']}.zip").exists()


def test_registrar_snapshot_no_reutiliza_si_el_codigo_cambio(tmp_path):
    raiz = _proyecto(tmp_path)
    experimentos = tmp_path / "experiments"
    r1 = registrar_snapshot(raiz, experimentos / "exp_1")
    (raiz / "src" / "config.py").write_text("X = 999\n", encoding="utf-8")
    r2 = registrar_snapshot(raiz, experimentos / "exp_2")
    assert r1["code_hash"] != r2["code_hash"]
    assert r2["reutilizado"] is False
