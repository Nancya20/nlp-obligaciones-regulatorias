"""Diagnóstico del encabezado y BOM siempre fuera (regla de normalización ya registrada: aplicarla, no es regla nueva). Datos SINTÉTICOS."""
import hashlib

import pytest

from src.analysis import adjudicacion_gold as aj
from src.analysis import control_adjudicacion as ca

CAB = ",".join(aj.CAMPOS)
BOM = bytes([0xEF, 0xBB, 0xBF])
CUERPO = ["frag_0000000000.txt,Sí,,Mandato,Operador,Observación con ñ y tilde", "frag_0000000001.txt,no,constitutiva,,,"]


def _bytes(cabecera=CAB, filas=CUERPO, cod="cp1252", bom=False):
    b = (cabecera + "\r\n" + "\r\n".join(filas) + "\r\n").encode(cod)
    return (BOM + b) if bom else b


def test_encabezado_esperado_mide_84_caracteres_y_la_bom_leida_como_cp1252_lo_lleva_a_87():
    assert len(CAB) == 84
    assert len("ï»¿" + CAB) == 87 and BOM.decode("cp1252") == "ï»¿"


@pytest.mark.parametrize("cod", ["cp1252", "utf-8"])
def test_la_bom_se_quita_siempre_sea_cual_sea_la_codificacion_del_resto(tmp_path, cod):
    limpio, e0 = aj.normalizar_bytes(_bytes(cod=cod))
    con_bom, e1 = aj.normalizar_bytes(_bytes(cod=cod, bom=True))                      # BOM UTF-8 + contenido cp1252: el caso de la entrega real
    assert con_bom == limpio and e1["codificacion"] == cod + "+bom" and e0["codificacion"] == cod
    assert con_bom[0]["nombre_documento"] == "frag_0000000000.txt" and con_bom[0]["es_obligacion"] == "si" and con_bom[0]["observaciones"] == "Observación con ñ y tilde"


def test_bom_mas_cp1252_pasa_por_la_herramienta_y_no_cambia_ninguna_etiqueta(tmp_path):
    paquete = tmp_path / "p" / "documentos"
    paquete.mkdir(parents=True)
    for n in ("frag_0000000000.txt", "frag_0000000001.txt"):
        (paquete / n).write_text("Texto inventado.", encoding="utf-8")
    ruta = tmp_path / "a.csv"
    ruta.write_bytes(_bytes(bom=True))
    inf = ca.controlar_archivo(ruta, paquete, tmp_path / "s")
    assert inf["documentos_validos"] == 2 and inf["formato_ok"] and inf["normalizacion"]["codificacion"] == "cp1252+bom"
    assert inf["normalizacion"]["sha256_original"] == hashlib.sha256(ruta.read_bytes()).hexdigest()


def _error(datos):
    with pytest.raises(aj.AdjudicacionInvalida) as e:
        aj.normalizar_bytes(datos)
    return str(e.value)


def test_diagnostico_por_posicion_con_nombre_distinto_e_invisibles_en_hex():
    cab = "nombre_documento,Es_Obligacion ,subtipo_no_obligacion,\ttipo,destinatario,observaciones"
    msg = _error(_bytes(cabecera=cab))
    assert "posición 2: esperado «es_obligacion», encontrado «Es_Obligacion »; caracteres invisibles (hex): 20" in msg
    assert "posición 4: esperado «tipo», encontrado «\ttipo»; caracteres invisibles (hex): 09" in msg
    assert "posición 1" not in msg and "posición 3" not in msg and "posición 5" not in msg                  # las que coinciden no se reportan
    assert "separador «,»" in msg and "codificación cp1252" in msg


def test_diagnostico_nbsp_y_columnas_de_menos_o_de_mas():
    msg = _error(_bytes(cabecera="nombre_documento,es_obligacion,subtipo_no_obligacion,tipo ,destinatario"))
    assert "caracteres invisibles (hex): a0" in msg and "posición 6: esperado «observaciones», no hay columna" in msg
    msg = _error(_bytes(cabecera=CAB + ",extra"))
    assert "1 columna(s) de más" in msg


def test_nombre_de_columna_distinto_se_muestra_solo_si_se_parece():
    msg = _error(_bytes(cabecera=CAB.replace("destinatario", "Destinatario_final")))
    assert "encontrado «Destinatario_final»" in msg                                                         # parecido a destinatario: se muestra
    msg = _error(_bytes(cabecera=CAB.replace("tipo,destinatario", "zzzz,qqqq")))
    assert "encontrado un nombre no reconocido de 4 caracteres" in msg and "zzzz" not in msg


def test_sin_encabezado_la_primera_fila_de_datos_no_se_imprime(tmp_path):
    datos = ("frag_0000000000.txt,VALOR-SENTINELA,,mandato,operador,OBS-SENTINELA\r\n" + "\r\n".join(CUERPO) + "\r\n").encode("cp1252")
    msg = _error(datos)
    assert "SENTINELA" not in msg.upper() and "frag_0000000000" not in msg and "no reconocido" in msg


def test_el_comando_no_imprime_valores_con_encabezado_roto(tmp_path, capsys):
    ruta = tmp_path / "a.csv"
    ruta.write_bytes(("VALOR-SENTINELA,x,y,z,w,v\r\n" + "\r\n".join(CUERPO) + "\r\n").encode("cp1252"))
    rc = ca.main(["--csv", str(ruta), "--paquete-documentos", str(tmp_path), "--salida", str(tmp_path / "s")])
    fuera = capsys.readouterr()
    assert rc == 2 and "SENTINELA" not in (fuera.out + fuera.err).upper()


def test_punto_y_coma_unico_al_final_de_la_linea_se_elimina_en_encabezado_y_filas():
    filas = ["frag_0000000000.txt,si,,mandato,operador,una observación;", "frag_0000000001.txt,no,constitutiva,,,;"]
    datos = _bytes(cabecera=CAB + ";", filas=filas)                                          # encabezado con «;» final y filas con «;» final (en observaciones)
    f, est = aj.normalizar_bytes(datos)
    assert est["puntos_y_coma_finales_quitados"] == 3 and est["filas"] == 2 and est["filas_con_columnas_distintas"] == 0
    assert f[0]["observaciones"] == "una observación" and f[0]["tipo"] == "mandato" and f[1]["observaciones"] == ""
    limpio, _ = aj.normalizar_bytes(_bytes(filas=["frag_0000000000.txt,si,,mandato,operador,una observación", "frag_0000000001.txt,no,constitutiva,,,"]))
    assert f == limpio                                                                         # misma entrega que sin el «;» final


def test_punto_y_coma_dentro_de_una_columna_de_etiqueta_sigue_siendo_valor_no_permitido(tmp_path):
    paquete = tmp_path / "p" / "documentos"
    paquete.mkdir(parents=True)
    for n in ("frag_0000000000.txt", "frag_0000000001.txt"):
        (paquete / n).write_text("Texto inventado.", encoding="utf-8")
    filas = ["frag_0000000000.txt,si,,mandato;prohibicion,operador,obs;", "frag_0000000001.txt,no,constitutiva,,,"]      # «;» dentro de tipo
    ruta = tmp_path / "a.csv"
    ruta.write_bytes(_bytes(cabecera=CAB + ";", filas=filas))
    inf = ca.controlar_archivo(ruta, paquete, tmp_path / "s")
    assert inf["valores_no_permitidos"] == 1 and inf["documentos_validos"] == 1 and inf["pedir_correccion"] is True
    assert inf["problemas_por_documento"] == {"frag_0000000000.txt": ["columna tipo: valor no permitido"]}
    assert inf["normalizacion"]["puntos_y_coma_finales_quitados"] == 2                         # el del encabezado y el de la primera fila; el de dentro de tipo no se toca


def test_doble_punto_y_coma_al_final_no_se_toca():
    f, est = aj.normalizar_bytes(_bytes(filas=["frag_0000000000.txt,si,,mandato,operador,obs;;"]))
    assert est["puntos_y_coma_finales_quitados"] == 0 and f[0]["observaciones"] == "obs;;"


def test_encabezado_con_punto_y_coma_final_y_el_caso_real_pasan_por_la_herramienta(tmp_path):
    paquete = tmp_path / "p" / "documentos"
    paquete.mkdir(parents=True)
    for n in ("frag_0000000000.txt", "frag_0000000001.txt"):
        (paquete / n).write_text("Texto inventado.", encoding="utf-8")
    ruta = tmp_path / "a.csv"
    ruta.write_bytes(_bytes(cabecera=CAB + ";"))
    inf = ca.controlar_archivo(ruta, paquete, tmp_path / "s")
    assert inf["documentos_validos"] == 2 and inf["formato_ok"] is True


def test_diagnostico_no_muestra_texto_de_una_fila_de_datos_aunque_se_parezca_a_un_nombre():
    for primera in ("observaciones,operador,mandato,tipo,si,destinatario", "tipo,tipo,tipo,tipo,tipo,observaciones", "frag_0000000000.txt,si,,mandato,operador,observaciones"):
        msg = _error((primera + "\r\n" + "\r\n".join(CUERPO) + "\r\n").encode("cp1252"))
        assert "no reconocido" in msg and "encontrado «" not in msg, primera
    # y con un encabezado claro (al menos 4 posiciones idénticas) sí se muestra
    assert "encontrado «observaciones;;»" in _error(_bytes(cabecera=CAB + ";").replace(b"observaciones;", b"observaciones;;"))

CRLF = chr(13) + chr(10)


# ------------------------------------------------------------------ filas con más o menos de 6 columnas (regla del 2026-11-19, plan §10)
DOC0, DOC1 = "frag_0000000000.txt", "frag_0000000001.txt"
PAQ = {DOC0, DOC1}


def _filas_crudas(*lineas):
    return (CAB + CRLF + CRLF.join(lineas) + CRLF).encode("cp1252")


def test_7_y_8_columnas_con_las_5_primeras_validas_se_aceptan_y_se_unen_en_observaciones():
    f, est = aj.normalizar_bytes(_filas_crudas(f"{DOC0},si,,mandato,operador,primera parte,segunda parte", f"{DOC1},no,constitutiva,,,a,b,c"), PAQ)
    assert est["filas_con_mas_de_6_columnas_unidas_en_observaciones"] == 2 and est["filas_con_columnas_distintas"] == 0 and est["filas"] == 2
    assert f[0]["observaciones"] == "primera parte,segunda parte" and f[1]["observaciones"] == "a,b,c"
    assert f[0]["tipo"] == "mandato" and f[1]["subtipo_no_obligacion"] == "constitutiva"


def test_7_columnas_con_un_tipo_no_valido_se_rechaza_y_no_se_infiere_nada():
    f, est = aj.normalizar_bytes(_filas_crudas(f"{DOC0},si,,obligacion,operador,obs,extra", f"{DOC1},no,,,,"), PAQ)
    assert [x["nombre_documento"] for x in f] == [DOC1]
    assert est["filas_rechazadas_con_mas_de_6_columnas"] == 1 and est["filas_con_menos_de_6_columnas"] == 0 and est["documentos_con_fila_rechazada"] == [DOC0]


def test_5_columnas_se_rechaza():
    f, est = aj.normalizar_bytes(_filas_crudas(f"{DOC0},si,,mandato,operador", f"{DOC1},no,,,,"), PAQ)
    assert [x["nombre_documento"] for x in f] == [DOC1]
    assert est["filas_con_menos_de_6_columnas"] == 1 and est["filas_rechazadas_con_mas_de_6_columnas"] == 0 and est["documentos_con_fila_rechazada"] == [DOC0]


def test_mas_de_6_columnas_con_nombre_que_no_es_del_paquete_se_rechaza():
    f, est = aj.normalizar_bytes(_filas_crudas("frag_ffffffffff.txt,si,,mandato,operador,a,b", f"{DOC1},no,,,,"), PAQ)
    assert [x["nombre_documento"] for x in f] == [DOC1] and est["filas_rechazadas_con_mas_de_6_columnas"] == 1 and est["documentos_con_fila_rechazada"] == []


def test_fila_envuelta_con_7_columnas_y_prefijo_valido_tambien_se_une(tmp_path):
    envuelta = '"' + f"{DOC0},si,,mandato,operador,obs,mas" + '"'
    f, est = aj.normalizar_bytes((CAB + CRLF + envuelta + CRLF).encode("utf-8"), PAQ)
    assert est["filas_desenvueltas"] == 1 and est["filas_con_mas_de_6_columnas_unidas_en_observaciones"] == 1 and f[0]["observaciones"] == "obs,mas"


def test_el_informe_distingue_fila_rechazada_de_documento_sin_fila(tmp_path):
    paquete = tmp_path / "p" / "documentos"
    paquete.mkdir(parents=True)
    docs = [f"frag_000000000{i}.txt" for i in range(4)]
    for n in docs:
        (paquete / n).write_text("Texto inventado.", encoding="utf-8")
    ruta = tmp_path / "a.csv"
    ruta.write_bytes(_filas_crudas(f"{docs[0]},si,,mandato,operador,a,b", f"{docs[1]},si,,obligacion,operador,a,b", f"{docs[2]},si,,mandato"))          # docs[3] sin fila
    inf = ca.controlar_archivo(ruta, paquete, tmp_path / "s")
    p = inf["problemas_por_documento"]
    assert docs[0] not in p and inf["documentos_validos"] == 1
    assert p[docs[1]] == p[docs[2]] == ["fila rechazada: número de columnas distinto de 6 o columnas 1 a 5 no válidas"] and p[docs[3]] == ["falta: no tiene fila en el CSV"]
    assert inf["normalizacion"]["filas_con_menos_de_6_columnas"] == 1 and inf["normalizacion"]["filas_rechazadas_con_mas_de_6_columnas"] == 1


def test_celda_entre_comillas_con_saltos_de_linea_es_un_solo_registro():
    obs = '"primera linea' + chr(10) + 'segunda linea con coma, y tercera' + chr(10) + 'cierre"'
    f, est = aj.normalizar_bytes(_filas_crudas(f"{DOC0},si,,mandato,operador,{obs}", f"{DOC1},no,,,,"), PAQ)
    assert est["filas"] == 2 and est["filas_con_columnas_distintas"] == 0 and est["registros_con_saltos_de_linea_entre_comillas"] == 1
    assert f[0]["observaciones"] == "primera linea" + chr(10) + "segunda linea con coma, y tercera" + chr(10) + "cierre" and f[0]["tipo"] == "mandato" and f[1]["es_obligacion"] == "no"


def test_fila_envuelta_con_saltos_de_linea_y_punto_y_coma_final_tambien_se_une():
    envuelta = '"' + f"{DOC0},si,,mandato,operador," + '""linea uno' + chr(10) + 'linea dos"";"'
    f, est = aj.normalizar_bytes((CAB + CRLF + envuelta + CRLF).encode("utf-8"), PAQ)
    assert est["filas"] == 1 and est["filas_con_columnas_distintas"] == 0 and f[0]["nombre_documento"] == DOC0 and f[0]["es_obligacion"] == "si"


def test_lineas_de_continuacion_sueltas_siguen_rechazandose():
    f, est = aj.normalizar_bytes(_filas_crudas(f"{DOC0},si,,mandato,operador,obs", "texto suelto sin comillas,otra celda", f"{DOC1},no,,,,"), PAQ)
    assert [x["nombre_documento"] for x in f] == [DOC0, DOC1] and est["filas_con_menos_de_6_columnas"] == 1
