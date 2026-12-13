import datetime as dt

from src.corpus.metadatos import extraer_metadatos

HOY = dt.date(2026, 9, 20)


def test_borrador_con_guiones_en_el_nombre_no_es_norma():
    md = extraer_metadatos("V0-Proyecto-Norma-Técnica-Soterramiento_08AGO2016.pdf", "", ["RESOLUCIÓN No. X texto"], HOY)
    assert md["tipo_documento"] == "proyecto_normativo"
    assert md["fecha_nombre_archivo"] == dt.date(2016, 8, 8)


def test_informe_no_hereda_el_anio_del_numero_que_cita():
    # el número ARCOTEL-2018-1012 del nombre es el de OTRA norma; el informe es de 2026
    md = extraer_metadatos("informe_actualizacion_resolucion_arcotel-2018-1012_version_1_2026.pdf", "Propuestas",
                           ["INFORME de actualización"], HOY)
    assert md["anio_efectivo"] == 2026


def test_norma_toma_el_anio_de_su_propio_numero():
    md = extraer_metadatos("RESOLUCION-05-03-ARCOTEL-2016-reglamento.pdf", "",
                           ["RESOLUCIÓN No. ARCOTEL-2016-0005 texto"], HOY)
    assert md["tipo_documento"] == "norma"
    assert md["anio_efectivo"] == 2016 and md["anio_fuente"] == "numero_de_la_norma"


def test_ro_citado_en_un_considerando_no_es_la_fecha_efectiva():
    # caso real: ARCOTEL-2026-0086 cita el RO de la LOT (2015); su fecha es la de "Dado en Quito" (2026)
    paginas = ["RESOLUCIÓN No. ARCOTEL-2026-0086\nCONSIDERANDO:",
               "Que, la LOT, publicada en el\nRegistro Oficial No. 439 de 18 de febrero de 2015, dispone:",
               "RESUELVE:\nDado en Quito, D.M, el 21 de abril de 2026."]
    md = extraer_metadatos("resolucion_arcotel-2026-0086.pdf", "", paginas, HOY)
    assert md["fecha_efectiva"] == dt.date(2026, 4, 21)
    assert md["fecha_efectiva_fuente"] == "expedicion_dado_en"
    assert md["fecha_ro"] is None or md["fecha_ro_confianza"] != "alta"


def test_jerarquia_y_emisor_desde_un_nombre_con_guiones_bajos_sin_texto():
    # caso real: resoluciones del Directorio escaneadas (sin capa de texto) cuyo único dato es el nombre
    md = extraer_metadatos("resolucion_01-01so-arcotel-2026_suscritas.pdf", "", ["", ""], HOY)
    assert md["jerarquia"] == "resolucion" and md["tipo_documento"] == "norma" and md["emisor"] == "ARCOTEL"


def test_autoridad_emisora_por_el_texto():
    p = ["RESOLUCIÓN No. ARCOTEL-2026-0031\nCOORDINACIÓN GENERAL JURÍDICA\nAGENCIA DE REGULACIÓN Y CONTROL"]
    assert extraer_metadatos("x.pdf", "", p, HOY)["autoridad_emisora"] == "coord_juridica"
    p = ["RESOLUCIÓN Nro. ARCOTEL-2025-0092\nEL DIRECTOR EJECUTIVO DE LA AGENCIA DE REGULACIÓN"]
    assert extraer_metadatos("x.pdf", "", p, HOY)["autoridad_emisora"] == "direccion_ejecutiva"


def test_encabezado_lexis_da_la_fecha_ro():
    paginas = ["LEXIS S.A.\nCÓDIGO ORGÁNICO ADMINISTRATIVO, COA\nTipo norma: CÓDIGO ORGÁNICO\nFecha de publicación: 2017-07-07\n"
               "Tipo publicación: Registro Oficial Suplemento\nNúmero de publicación: 31\nFecha de última modificación: 2024-03-25"]
    md = extraer_metadatos("COA.pdf", "", paginas, HOY)
    assert md["fecha_efectiva"] == dt.date(2017, 7, 7) and md["ro_edicion_numero"] == "31"
    assert md["fecha_ultima_modificacion"] == dt.date(2024, 3, 25)


def test_resolucion_de_arcotel_cita_la_constitucion_antes_que_su_propia_denominacion():
    # caso real del inventario: la cabecera cita la Constitución antes de decir RESOLUCIÓN y el texto la clasificaba como «constitucion»
    p = ["Registro Oficial\nVISTOS: la CONSTITUCIÓN DE LA REPÚBLICA y la LEY ORGÁNICA DE TELECOMUNICACIONES.\nRESOLUCIÓN No. ARCOTEL-2017-0056"]
    md = extraer_metadatos("ARCOTEL-2017-0056_RO965_2017-03-17.pdf", "", p, HOY)
    assert md["jerarquia"] == "resolucion" and md["jerarquia_origen"] == "nombre_archivo"
    assert md["jerarquia_original"] == "constitucion" and md["jerarquia_corregida"] == "resolucion" and md["tipo_documento"] == "norma"


def test_resolucion_del_directorio_por_el_patron_numerico_del_nombre():
    p = ["Registro Oficial\nCONSIDERANDO: la LEY ORGÁNICA DE TELECOMUNICACIONES\nRESOLUCIÓN No. 005-05-ARCOTEL-2015"]
    md = extraer_metadatos("005-05-ARCOTEL-2015_RO571_2015-08-24.pdf", "", p, HOY)
    assert md["jerarquia"] == "resolucion" and md["jerarquia_original"] == "ley_organica"
    md = extraer_metadatos("res_05-02so-arcotel-2026_13022026-1.pdf", "", ["CÓDIGO ORGÁNICO ADMINISTRATIVO\nRESOLUCIÓN"], HOY)
    assert md["jerarquia"] == "resolucion"


def test_resolucion_cuyo_texto_ya_dice_resolucion_no_cambia():
    md = extraer_metadatos("ARCOTEL-2018-0377_RO245_2018-05-21.pdf", "", ["RESOLUCIÓN No. ARCOTEL-2018-0377\nVISTOS: la LEY"], HOY)
    assert md["jerarquia"] == "resolucion" and md["jerarquia_original"] == "resolucion" and md["jerarquia_origen"] == "texto"


def test_el_nombre_no_corrige_lo_que_no_es_resolucion_de_arcotel():
    # una ley que cita un número ARCOTEL en el nombre de otro documento, un oficio ARCOTEL-CCON y un informe no se reclasifican
    md = extraer_metadatos("LEY ORGANICA DE TELECOMUNICACIONES.pdf", "", ["LEY ORGÁNICA DE TELECOMUNICACIONES"], HOY)
    assert md["jerarquia"] == md["jerarquia_original"] == md["jerarquia_corregida"] == "ley_organica"
    md = extraer_metadatos("ARCOTEL-CCON-2020-0712-OF.pdf", "", ["LEY ORGÁNICA DE TELECOMUNICACIONES\nOficio"], HOY)
    assert md["jerarquia"] == md["jerarquia_original"] == md["jerarquia_corregida"] == "ley_organica"
    md = extraer_metadatos("informe_actualizacion_resolucion_arcotel-2018-1012_version_1_2026.pdf", "Propuestas",
                           ["INFORME de actualización: la LEY ORGÁNICA"], HOY)
    assert md["tipo_documento"] != "norma" and md["jerarquia_original"] == md["jerarquia_corregida"]


def test_lo_indeterminado_no_se_convierte_en_resolucion_por_el_nombre():
    md = extraer_metadatos("ARCOTEL-2017-1286_RO167_2018-01-24.pdf", "", ["Acta sin denominación reconocible"], HOY)
    assert md["jerarquia"] == md["jerarquia_original"] == "indeterminada"
