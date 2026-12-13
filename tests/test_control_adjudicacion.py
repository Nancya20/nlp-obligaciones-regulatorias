"""Control de formato de la adjudicación (CSV): pasa por el guardián con el propósito `gold_control_formato` y no imprime ni guarda distribuciones de etiquetas.
Todo con datos SINTÉTICOS (nunca las entregas reales). Corrección del 2026-11-18 (el control de A4 se corrió fuera del guardián e imprimió un conteo agregado)."""
import ast
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from src import guard
from src.analysis import adjudicacion_gold as aj
from src.analysis import control_adjudicacion as ca

DOCS = [f"frag_{i:010x}.txt" for i in range(10)]
CAL_CAB = ["ejemplo", "es_obligacion", "subtipo_no_obligacion", "tipo", "destinatario", "observaciones"]


def _paquete(tmp_path):
    d = tmp_path / "paquete" / "documentos"
    d.mkdir(parents=True)
    for n in DOCS:
        (d / n).write_text("Texto inventado de una disposición ficticia.", encoding="utf-8")
    return d


def _csv_filas(extra=None, quitar=0):
    filas = []
    for i, n in enumerate(DOCS):
        if i % 3 == 0:
            filas.append([n, "no", "constitutiva" if i % 2 == 0 else "", "", "", ""])
        else:
            filas.append([n, "si", "", "mandato", "operador", ""])
    if quitar:
        filas = filas[:-quitar]
    return filas + (extra or [])


def _zip(tmp_path, filas, nombre="entrega-calibracion-adjudicacion-usuario.uno.zip", calibracion=True):
    ruta = tmp_path / "entrada" / nombre
    ruta.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(ruta, "w") as z:
        z.writestr("adjudicacion.csv", "\r\n".join(",".join(f) for f in [aj.CAMPOS] + filas) + "\r\n")
        if calibracion:
            z.writestr("calibracion-usuario.uno.csv", ",".join(CAL_CAB) + "\r\n" + "\r\n".join(f"e{i},si,,mandato,operador," for i in range(8)) + "\r\n")
    return ruta


def _log():
    return Path(guard.RUTA_LOG).read_text(encoding="utf-8") if Path(guard.RUTA_LOG).exists() else ""


def test_el_control_pasa_por_el_guardian_con_el_proposito_gold_control_formato(tmp_path):
    paquete = _paquete(tmp_path)
    inf = ca.controlar_entrega(_zip(tmp_path, _csv_filas()), paquete, tmp_path / "salida")
    lineas = [l for l in _log().splitlines() if "gold_control_formato" in l]
    assert lineas and all("\tOK\t" in l for l in lineas), _log()
    assert inf["formato_ok"] and not inf["pedir_correccion"]
    assert inf["documentos_esperados"] == inf["documentos_encontrados"] == inf["documentos_validos"] == 10


def test_leer_adjudicacion_exige_el_proposito_y_el_guardian_deniega_los_demas(tmp_path):
    csv_ruta = tmp_path / "a.csv"
    with open(csv_ruta, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(aj.CAMPOS)
        w.writerows(_csv_filas())
    with pytest.raises(TypeError):
        aj.leer_adjudicacion(csv_ruta, set(DOCS))                                   # sin propósito no se puede leer
    with pytest.raises(guard.TestAccessError):
        aj.leer_adjudicacion(csv_ruta, set(DOCS), "exploracion")                    # un propósito no permitido se deniega y queda registrado
    assert "\tDENEGADO\texploracion\t" in _log()
    res, err = aj.leer_adjudicacion(csv_ruta, set(DOCS), "gold_control_formato")
    assert len(res) == 10 and not err and "\tOK\tgold_control_formato\t" in _log()


def test_ningun_llamador_de_leer_adjudicacion_omite_el_proposito():
    for ruta in Path("src").rglob("*.py"):
        for nodo in ast.walk(ast.parse(ruta.read_text(encoding="utf-8"))):
            if isinstance(nodo, ast.Call) and getattr(nodo.func, "id", getattr(nodo.func, "attr", None)) == "leer_adjudicacion":
                assert len(nodo.args) + len(nodo.keywords) >= 3, f"{ruta}:{nodo.lineno} llama a leer_adjudicacion sin propósito"


def test_el_informe_no_trae_distribuciones_de_etiquetas_ni_por_pantalla_ni_en_el_archivo(tmp_path, capsys):
    paquete = _paquete(tmp_path)
    zip_ruta = _zip(tmp_path, _csv_filas())
    antes = hashlib.sha256(zip_ruta.read_bytes()).hexdigest()
    cod = ca.main(["--entrega", str(zip_ruta), "--paquete-documentos", str(paquete), "--salida", str(tmp_path / "salida")])
    pantalla = capsys.readouterr().out
    archivo = (tmp_path / "salida" / f"control_{zip_ruta.stem}.json").read_text(encoding="utf-8")
    assert cod == 0
    for texto in (pantalla, archivo):
        for prohibido in ("mandato", "prohibicion", "habilitacion", "operador", "regulador", "usuario_final", "constitutiva", "\"si\"", "\"no\"", "es_obligacion", "distribucion"):
            assert prohibido not in texto, prohibido
    assert set(json.loads(archivo)) <= ca.CLAVES_DEL_INFORME
    # los ZIP originales no se tocan
    assert hashlib.sha256(zip_ruta.read_bytes()).hexdigest() == antes
    assert (tmp_path / "salida" / "derivados" / zip_ruta.stem / "adjudicacion.csv").exists()


def test_faltantes_ajenos_valores_y_reglas_por_clase(tmp_path, capsys):
    paquete = _paquete(tmp_path)
    filas = _csv_filas(extra=[["frag_ffffffffff.txt", "si", "", "mandato", "operador", ""]], quitar=1)       # uno ajeno y uno faltante
    filas[1] = [DOCS[1], "si", "", "", "", ""]                                                              # R8: sí sin ningún par con tipo
    filas[0] = [DOCS[0], "no", "", "mandato", "", ""]                                                       # R9: no con pares que tienen tipo
    filas[2] = [DOCS[2], "talvez", "", "", "", ""]                                                          # valor no permitido
    cod = ca.main(["--entrega", str(_zip(tmp_path, filas)), "--paquete-documentos", str(paquete), "--salida", str(tmp_path / "salida")])
    inf = json.loads(next((tmp_path / "salida").glob("control_*.json")).read_text(encoding="utf-8"))
    assert cod == 1 and inf["pedir_correccion"] and not inf["formato_ok"]
    assert inf["documentos_faltantes"] == 1 and inf["documentos_ajenos"] == 1 and inf["valores_no_permitidos"] == 1
    assert inf["reglas_por_clase"] == {"R8 (clase b)": 1, "R9 (clase b)": 1}
    assert DOCS[9] in inf["documentos_con_problemas"] and DOCS[1] in inf["documentos_con_problemas"]
    assert "talvez" not in capsys.readouterr().out                                                           # nunca se imprime el contenido de las celdas


def test_calibracion_solo_estructura_y_entrega_mal_formada(tmp_path):
    paquete = _paquete(tmp_path)
    sin_cal = ca.controlar_entrega(_zip(tmp_path, _csv_filas(), nombre="e1.zip", calibracion=False), paquete, tmp_path / "s1")
    assert sin_cal["pedir_correccion"] and sin_cal["calibracion"] == {"columnas_ok": False, "filas": 0}
    ok = ca.controlar_entrega(_zip(tmp_path, _csv_filas(), nombre="e2.zip"), paquete, tmp_path / "s2")
    assert ok["calibracion"] == {"columnas_ok": True, "filas": 8}
    malo = tmp_path / "entrada" / "malo.zip"
    with zipfile.ZipFile(malo, "w") as z:
        z.writestr("carpeta/adjudicacion.csv", "x")                                                          # ruta con carpeta: no se extrae
    with pytest.raises(aj.AdjudicacionInvalida):
        ca.controlar_entrega(malo, paquete, tmp_path / "s3")
