import datetime as dt

from src.corpus.fechas import buscar_fechas, fecha_ro_membrete, fechas_expedicion

HOY = dt.date(2026, 9, 20)


def _f(texto, **kw):
    return [c["fecha"] for c in buscar_fechas(texto, HOY, **kw)]


def test_formatos_en_espanol():
    assert _f("Quito, D.M., 21 de abril de 2026") == [dt.date(2026, 4, 21)]
    assert _f("Lunes 5 de Abril del 2010") == [dt.date(2010, 4, 5)]
    assert _f("Registro Oficial Suplemento 31 de 07-jul-2017") == [dt.date(2017, 7, 7)]
    assert _f("a los 15 días del mes de diciembre de 2023") == [dt.date(2023, 12, 15)]
    assert _f("Fecha: 2023-12-28 10:15:33 -05:00") == [dt.date(2023, 12, 28)]
    assert _f("14/12/2023") == [dt.date(2023, 12, 14)]


def test_descarta_fechas_invalidas_y_futuras():
    assert _f("31 de febrero de 2020") == []
    assert _f("1 de enero de 2030") == []
    assert _f("1 de enero de 1950") == []


def test_compacto_solo_en_nombre_de_archivo():
    assert _f("22072022_t4_ppt") == []
    assert _f("22072022_t4_ppt", es_nombre_archivo=True) == [dt.date(2022, 7, 22)]


def test_ro_membrete_repetido_en_paginas_es_alta():
    paginas = ["\nTercer Suplemento  --  Registro Oficial Nº 439  --  Miércoles 18 de febrero de 2015  --  3\nLEY ORGÁNICA",
               "4  --  Tercer Suplemento  --  Registro Oficial Nº 439  --  Miércoles 18 de febrero de 2015\ntexto"]
    c = fecha_ro_membrete(paginas, HOY)
    assert c and c[0]["fecha"] == dt.date(2015, 2, 18) and c[0]["confianza"] == "alta"
    assert c[0]["edicion_numero"] == "439"


def test_ro_al_inicio_de_la_pagina_1_es_alta():
    paginas = ["Registro Oficial Suplemento 31 de 07-jul-2017 Última modificación: 14-feb-2023\nCÓDIGO ORGÁNICO"]
    c = fecha_ro_membrete(paginas, HOY)
    assert c[0]["fecha"] == dt.date(2017, 7, 7) and c[0]["confianza"] == "alta"


def test_ro_citado_en_considerandos_no_es_membrete():
    # caso real: ARCOTEL-2026-0086 cita el RO de la LOT en un considerando (línea partida)
    paginas = ["RESOLUCIÓN No. ARCOTEL-2026-0086\nCONSIDERANDO:", "texto\nQue, la Ley Orgánica de Telecomunicaciones, publicada en el\n"
               "Registro Oficial No. 439 de 18 de febrero de 2015, dispone:"]
    c = fecha_ro_membrete(paginas, HOY)
    assert not c or all(x["confianza"] == "media" for x in c)


def test_expedicion_dado_en_en_cualquier_pagina():
    paginas = ["RESOLUCIÓN ARCOTEL-2026-0086\nCONSIDERANDO: Que con memorando de 17 de abril de 2026", "RESUELVE:\nArt. 1.- Expedir.",
               "Dado en Quito, D.M, el 21 de abril de 2026.\nMgs. Jorge", "ANEXO 1 texto"]
    e = fechas_expedicion(paginas, HOY)
    assert e[0] == {"fecha": dt.date(2026, 4, 21), "origen": "dado_en"}


def test_expedicion_firma_electronica():
    e = fechas_expedicion(["texto", "Firmado electrónicamente por:\nFecha: 2023-12-28 10:15:33 -05:00"], HOY)
    assert e[0]["origen"] == "firma_electronica" and e[0]["fecha"] == dt.date(2023, 12, 28)
