import zipfile

import docx

from src.corpus.descartados import describir


def _docx(ruta, lineas):
    d = docx.Document()
    for ln in lineas:
        d.add_paragraph(ln)
    d.save(str(ruta))


def test_borrador_de_resolucion_arcotel_2026_dispara_alerta(tmp_path):
    ruta = tmp_path / "proyecto.docx"
    _docx(ruta, ["RESOLUCIÓN Nro. ARCOTEL-2026-00XX", "LA AGENCIA DE REGULACIÓN Y CONTROL DE LAS TELECOMUNICACIONES", "ARCOTEL"])
    obs, alerta = describir(ruta)
    assert "ARCOTEL" in obs and "2025-2026" in alerta and "sin asignar" in alerta


def test_un_word_cualquiera_no_dispara_alerta(tmp_path):
    ruta = tmp_path / "formato.docx"
    _docx(ruta, ["MODELO DE PLAN DE CONTINGENCIA", "Contenido"])
    assert describir(ruta)[1] == ""


def test_zip_y_log_vacio(tmp_path):
    z = tmp_path / "a.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("portadores.doc", "x")
    assert "portadores.doc" in describir(z)[0]
    log = tmp_path / "debug.log"
    log.write_bytes(b"")
    assert "vacío" in describir(log)[0]
