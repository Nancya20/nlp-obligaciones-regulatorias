"""Normalización de formato de la adjudicación (regla del 2026-11-19, previa a la integración): codificación (cp1252/UTF-8 con BOM -> UTF-8), separador («;» -> «,») y valores (espacios, minúsculas, sin tildes).
NADA más: no se mapean sinónimos ni se infiere ningún valor. Todo con datos SINTÉTICOS. Verifica que ninguna etiqueta cambia de significado y que no se imprimen valores."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

from src import guard
from src.analysis import adjudicacion_gold as aj
from src.analysis import control_adjudicacion as ca

CRLF = chr(13) + chr(10)
DOCS = [f"frag_{i:010x}.txt" for i in range(6)]
LIMPIAS = [[DOCS[0], "no", "constitutiva", "", "", "Observación con tilde: ñandú"],
           [DOCS[1], "si", "", "mandato", "operador", ""],
           [DOCS[2], "si", "", "prohibicion", "usuario_final", ""],
           [DOCS[3], "si", "", "habilitacion", "regulador", ""],
           [DOCS[4], "si", "", "mandato", "", ""],
           [DOCS[5], "no", "", "", "", ""]]
ACENTUADAS = [[DOCS[0], " No ", "Constitutiva", "", "", "Observación con tilde: ñandú"],
              [DOCS[1], "SÍ", "", "Mandato", "Operador", ""],
              [DOCS[2], "Si", "", "PROHIBICIÓN", "usuario_final", ""],
              [DOCS[3], "sí", "", "Habilitación", " REGULADOR ", ""],
              [DOCS[4], "SI", "", "mandato", "", ""],
              [DOCS[5], "NO", "", "", "", ""]]


def _paquete(tmp_path):
    d = tmp_path / "paquete" / "documentos"
    d.mkdir(parents=True)
    for n in DOCS:
        (d / n).write_text("Texto inventado.", encoding="utf-8")
    return d


def _escribir(ruta, filas, codificacion="utf-8", sep=",", bom=False):
    texto = "\r\n".join(sep.join(f) for f in [aj.CAMPOS] + filas) + "\r\n"
    datos = texto.encode(codificacion)
    ruta.write_bytes((b"\xef\xbb\xbf" if bom else b"") + datos)
    return ruta


def _log():
    return Path(guard.RUTA_LOG).read_text(encoding="utf-8") if Path(guard.RUTA_LOG).exists() else ""


def _res(ruta):
    res, err = aj.leer_adjudicacion(ruta, set(DOCS), "gold_control_formato")
    return res, err


@pytest.mark.parametrize("variante", ["cp1252", "bom", "punto_y_coma", "mayusculas_y_tildes", "todo_junto"])
def test_ninguna_etiqueta_cambia_de_significado(tmp_path, variante):
    base, _ = _res(_escribir(tmp_path / "limpio.csv", LIMPIAS))
    assert len(base) == 6
    if variante == "cp1252":
        ruta = _escribir(tmp_path / "x.csv", LIMPIAS, "cp1252")
    elif variante == "bom":
        ruta = _escribir(tmp_path / "x.csv", LIMPIAS, bom=True)
    elif variante == "punto_y_coma":
        ruta = _escribir(tmp_path / "x.csv", LIMPIAS, sep=";")
    elif variante == "mayusculas_y_tildes":
        ruta = _escribir(tmp_path / "x.csv", ACENTUADAS)
    else:
        ruta = _escribir(tmp_path / "x.csv", ACENTUADAS, "cp1252", ";")
    res, err = _res(ruta)
    assert not err and res == base                      # exactamente la misma etiqueta final por documento


def test_no_se_mapean_sinonimos_ni_se_infiere_nada(tmp_path):
    filas = [[DOCS[0], "obligatorio", "", "", "", ""],                       # sinónimo de si: no se mapea
             [DOCS[1], "si", "", "mandato", "usuario final", ""],            # espacio en vez de guion bajo: no se corrige
             [DOCS[2], "si", "", "prohibición", "operador", ""],             # con tilde: sí se normaliza (valor permitido)
             [DOCS[3], "si", "", "obligacion", "operador", ""],              # tipo inexistente
             [DOCS[4], "no", "Constitutiva", "", "", ""],
             [DOCS[5], "s", "", "mandato", "operador", ""]]
    res, err = _res(_escribir(tmp_path / "x.csv", filas, "cp1252", ";"))
    assert set(res) == {DOCS[2], DOCS[4]}
    for d in (DOCS[0], DOCS[1], DOCS[3], DOCS[5]):
        assert any(e.startswith(d) and "valor no permitido" in e for e in err)


def test_solo_cambian_espacios_mayusculas_y_tildes_de_los_cuatro_valores():
    filas, est = aj.normalizar_bytes(("\r\n".join(";".join(f) for f in [aj.CAMPOS] + ACENTUADAS) + "\r\n").encode("cp1252"))
    assert est["codificacion"] == "cp1252" and est["separador"] == ";" and est["filas"] == 6 and est["filas_con_columnas_distintas"] == 0
    assert filas[0]["observaciones"] == "Observación con tilde: ñandú"        # observaciones no se toca
    assert filas[0]["nombre_documento"] == DOCS[0]
    assert {f["es_obligacion"] for f in filas} == {"si", "no"}
    assert {f["tipo"] for f in filas} == {"", "mandato", "prohibicion", "habilitacion"}
    assert est["valores_normalizados"] > 0


def test_archivo_ya_limpio_no_se_normaliza_nada(tmp_path):
    _, est = aj.normalizar_bytes(_escribir(tmp_path / "x.csv", LIMPIAS).read_bytes())
    assert est["valores_normalizados"] == 0 and est["codificacion"] == "utf-8" and est["separador"] == ","


def test_el_encabezado_distinto_sigue_siendo_invalido(tmp_path):
    ruta = tmp_path / "x.csv"
    ruta.write_bytes("otro,encabezado\r\n1,2\r\n".encode("utf-8"))
    with pytest.raises(aj.AdjudicacionInvalida):
        aj.normalizar_bytes(ruta.read_bytes())


def _con_filas_envueltas(tmp_path, celdas_por_fila):
    """Cada fila entera va entre comillas, en una sola celda (como la deja Excel al guardar mal); el encabezado queda normal."""
    lineas = [",".join(aj.CAMPOS)] + ['"' + c.replace('"', '""') + '"' for c in celdas_por_fila]
    ruta = tmp_path / "envuelto.csv"
    ruta.write_bytes((CRLF.join(lineas) + CRLF).encode("utf-8"))
    return ruta


def test_fila_envuelta_con_las_6_columnas_se_vuelve_a_separar(tmp_path):
    ruta = _con_filas_envueltas(tmp_path, [",".join(f) for f in LIMPIAS[1:3]] + ['frag_0000000000.txt,no,constitutiva,,,"Con, coma ""y comillas"""'])
    filas, est = aj.normalizar_bytes(ruta.read_bytes())
    assert est["filas_desenvueltas"] == 3 and est["filas_con_columnas_distintas"] == 0 and est["filas"] == 3
    assert filas[2]["observaciones"] == 'Con, coma "y comillas"' and filas[2]["subtipo_no_obligacion"] == "constitutiva"
    res, err = aj.leer_adjudicacion(ruta, {DOCS[0], DOCS[1], DOCS[2]}, "gold_control_formato")
    assert not err and res[DOCS[1]]["pares"] == [("mandato", "operador")] and res[DOCS[2]]["pares"] == [("prohibicion", "usuario_final")]


@pytest.mark.parametrize("n_columnas", [5, 7])
def test_fila_envuelta_con_otro_numero_de_columnas_es_error_de_formato_y_no_se_infiere_nada(tmp_path, n_columnas):
    celdas = [DOCS[0], "si", "", "mandato", "operador", "x"]
    celdas = celdas[:5] if n_columnas == 5 else [DOCS[0], "si", "", "obligacion", "operador", "x", "VALOR-EXTRA-SENTINELA"]      # 7 columnas con un tipo no válido (con las 5 primeras válidas se acepta: regla del 2026-11-19)
    ruta = _con_filas_envueltas(tmp_path, [",".join(celdas), ",".join(LIMPIAS[1])])
    res, err = aj.leer_adjudicacion(ruta, {DOCS[0], DOCS[1]}, "gold_control_formato")
    assert DOCS[0] not in res and DOCS[1] in res                                  # la fila mala no entra ni se completa ni se recorta
    assert any("número de columnas distinto" in e for e in err) and any(e.startswith(DOCS[0]) and "falta" in e for e in err)
    _, est = aj.normalizar_bytes(ruta.read_bytes())
    assert est["filas_con_columnas_distintas"] == 1 and est["filas_desenvueltas"] == 2                       # las dos venían envueltas; la mala no entra


def test_fila_de_otro_numero_de_columnas_sin_envolver_tampoco_entra(tmp_path):
    ruta = tmp_path / "x.csv"
    ruta.write_bytes((",".join(aj.CAMPOS) + CRLF + f"{DOCS[0]},si,,mandato" + CRLF).encode("utf-8"))
    res, err = aj.leer_adjudicacion(ruta, {DOCS[0]}, "gold_control_formato")
    assert not res and any("número de columnas distinto" in e for e in err)


def test_nombres_que_no_son_de_documento_no_se_corrigen_ni_se_asignan_por_orden(tmp_path):
    paquete = _paquete(tmp_path)
    filas = [[str(i + 1), "si", "", "mandato", "operador", ""] for i in range(6)]       # números en lugar de nombres
    ruta = _escribir(tmp_path / "num.csv", filas)
    inf = ca.controlar_archivo(ruta, paquete, tmp_path / "salida")
    assert inf["documentos_validos"] == 0 and inf["documentos_faltantes"] == 6 and inf["documentos_ajenos"] == 6
    assert inf["normalizacion"]["nombres_sin_forma_de_documento"] == 6 and inf["valores_no_permitidos"] == 0


def test_el_control_deja_copia_derivada_con_sha256_y_no_toca_el_original(tmp_path):
    paquete = _paquete(tmp_path)
    ruta = _escribir(tmp_path / "orig.csv", ACENTUADAS, "cp1252", ";")
    antes = hashlib.sha256(ruta.read_bytes()).hexdigest()
    inf = ca.controlar_archivo(ruta, paquete, tmp_path / "salida")
    assert hashlib.sha256(ruta.read_bytes()).hexdigest() == antes                        # el original no se toca
    n = inf["normalizacion"]
    assert n["sha256_original"] == antes and n["codificacion"] == "cp1252" and n["separador"] == ";"
    derivado = tmp_path / "salida" / "derivados" / "orig_utf8.csv"
    assert hashlib.sha256(derivado.read_bytes()).hexdigest() == n["sha256_derivado"]
    texto = derivado.read_bytes().decode("utf-8")                                        # UTF-8 estricto, comas
    assert texto.splitlines()[0] == ",".join(aj.CAMPOS)
    with open(derivado, encoding="utf-8", newline="") as fh:
        assert len(list(csv.DictReader(fh))) == 6
    assert inf["formato_ok"] and inf["documentos_validos"] == 6 and inf["valores_no_permitidos"] == 0
    assert "\tOK\tgold_control_formato\t" in _log()                                      # por el guardián


def test_el_informe_y_la_pantalla_no_llevan_valores(tmp_path, capsys):
    paquete = _paquete(tmp_path)
    filas = [[d, "SÍ", "", "Mandato", "operador", "OBSERVACION-SENTINELA"] for d in DOCS]
    filas[0][3] = "VALOR-RARO-SENTINELA"
    ruta = _escribir(tmp_path / "orig.csv", filas, "cp1252", ";")
    rc = ca.main(["--csv", str(ruta), "--paquete-documentos", str(paquete), "--salida", str(tmp_path / "salida")])
    fuera = capsys.readouterr()
    archivo = (tmp_path / "salida" / "control_orig.json").read_text(encoding="utf-8")
    assert rc == 1
    for s in ("SENTINELA", "VALOR-RARO", "mandato", "operador"):
        assert s.lower() not in (fuera.out + fuera.err + archivo).lower()
    assert set(json.loads(archivo)) <= ca.CLAVES_DEL_INFORME
    assert json.loads(archivo)["valores_no_permitidos"] == 1


def test_el_comando_leer_no_imprime_valores_de_celda(tmp_path, capsys):
    paquete = _paquete(tmp_path)
    filas = [[d, "si", "", "mandato", "operador", ""] for d in DOCS]
    filas[1][3] = "VALOR-RARO-SENTINELA"
    ruta = _escribir(tmp_path / "x.csv", filas)
    rc = aj.main(["leer", "--csv", str(ruta), "--paquete-documentos", str(paquete)])
    fuera = capsys.readouterr()
    assert rc == 1 and "SENTINELA" not in (fuera.out + fuera.err).upper()


def test_problemas_por_documento_dicen_columna_o_regla_sin_valores(tmp_path):
    paquete = _paquete(tmp_path)
    filas = [[DOCS[0], "si", "", "VALOR-TIPO-SENTINELA", "operador", ""],            # columna tipo
             [DOCS[1], "si", "", "mandato", "DEST-SENTINELA", ""],                  # columna destinatario
             [DOCS[2], "si", "", "", "", ""],                                       # R8: si sin ningun par con tipo
             [DOCS[3], "", "", "mandato", "operador", ""],                          # R1: es_obligacion vacio
             [DOCS[4], "si", "", "mandato", "operador", ""]]                         # valido; DOCS[5] sin fila
    ruta = _escribir(tmp_path / "x.csv", filas)
    inf = ca.controlar_archivo(ruta, paquete, tmp_path / "salida")
    pd_ = inf["problemas_por_documento"]
    assert pd_[DOCS[0]] == ["columna tipo: valor no permitido"] and pd_[DOCS[1]] == ["columna destinatario: valor no permitido"]
    assert pd_[DOCS[2]] == ["regla R8"] and pd_[DOCS[3]] == ["regla R1"] and pd_[DOCS[5]] == ["falta: no tiene fila en el CSV"]
    assert DOCS[4] not in pd_
    assert "SENTINELA" not in json.dumps(inf).upper()
    assert set(inf) <= ca.CLAVES_DEL_INFORME


def test_base_de_correccion_conserva_valores_normalizados_agrega_faltantes_y_no_imprime(tmp_path, capsys):
    paquete = _paquete(tmp_path)
    filas = [[d, "SÍ", "", "Mandato", "OPERADOR", "obs de " + d] for d in DOCS[:5]]            # DOCS[5] sin fila
    filas[1][3] = "VALOR-RARO-SENTINELA"                                                          # valor no permitido: se conserva, no se corrige
    ruta = _escribir(tmp_path / "orig.csv", filas, "cp1252", ";")
    antes = hashlib.sha256(ruta.read_bytes()).hexdigest()
    rc = ca.main(["--csv", str(ruta), "--paquete-documentos", str(paquete), "--salida", str(tmp_path / "s"), "--base-correccion", str(tmp_path / "base")])
    fuera = capsys.readouterr()
    assert rc == 0 and hashlib.sha256(ruta.read_bytes()).hexdigest() == antes
    assert "SENTINELA" not in (fuera.out + fuera.err).upper() and "mandato" not in (fuera.out + fuera.err).lower()
    texto = (tmp_path / "base" / "adjudicacion.csv").read_bytes().decode("utf-8")
    lineas = texto.splitlines()
    assert lineas[0] == ",".join(aj.CAMPOS) and len(lineas) == 1 + 6
    with open(tmp_path / "base" / "adjudicacion.csv", encoding="utf-8", newline="") as fh:
        r = list(csv.DictReader(fh))
    assert r[0]["es_obligacion"] == "si" and r[0]["tipo"] == "mandato" and r[0]["destinatario"] == "operador"      # normalizado, mismo significado
    assert r[1]["tipo"] == "valor-raro-sentinela"                                                                  # no se arregla ni se mapea lo que no coincide
    assert all(r[i]["observaciones"] == "obs de " + DOCS[i] for i in range(5))
    assert r[5] == {c: (DOCS[5] if c == "nombre_documento" else "") for c in aj.CAMPOS}                           # faltante al final, resto vacío
    assert "\tOK\tgold_control_formato\t" in _log()
