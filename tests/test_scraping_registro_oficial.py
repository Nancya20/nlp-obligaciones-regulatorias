from src.scraping.registro_oficial import ReglasRobots, descubrir_meses, fecha_es, parsear_listado

UA = "nlp-regulatorio-tesis/0.1 (+investigacion academica USFQ MSDS)"

ROBOTS_RO = "User-agent: *\nDisallow: /wp-admin/\nAllow: /wp-admin/admin-ajax.php\n\nSitemap: https://www.registroficial.gob.ec/wp-sitemap.xml\n"

TARJETA = """<h2 class='title-folder-archivos'>Febrero</h2><section class='cards_container_post_imagen'><div class='card__item_post_imagen'>
<div class='row_post_imagen_texto'><h4 class='card__title_post_imagen'> Índice</h4><h4 class='card__title_numero_imagen'>Año I -  Nº  2</h4>
<p class='txt_fecha_post_imagen'>sábado, 28 febrero 2015</p><p class='txt_fecha_post_imagen'>36 PÁGINAS</p>
<a href='http://esacc.corteconstitucional.gob.ec/storage/api/v1/10_DWL_FL/abc' class='cta_post_imagen' data-post-id='301974' target='_blank'>Descargar</a></div></div></section>
<div class='k-pagination'><ul class='k-pagination__pages'><li class=' k-is-active '><a href="#" class="button-post-imagen-link" data-page="1"> 1</a></li>
<li><a href="#" class="button-post-imagen-link" data-page="3"> 3</a></li></ul></div>"""

ARBOL = """<ul><li class="kilur-primer-li">  2015<ul><li> <a class="post-imagen-link" data-id-carpeta="1993" data-mes-id="1980" data-name="Febrero" data-page="1" data-year-id="1970" href="#"> Febrero</a></li>
<li> <a class="post-imagen-link" data-id-carpeta="1993" data-mes-id="1981" data-name="Marzo" data-page="1" data-year-id="1970" href="#"> Marzo</a></li></ul></li>
<li class="kilur-primer-li">  Otros<ul><li><a class="post-imagen-link" data-name="Enero" data-year-id="1" data-mes-id="2" data-id-carpeta="3" href="#">Enero</a></li></ul></li></ul>"""


def test_robots_rfc9309_gana_la_regla_mas_especifica():
    # urllib.robotparser diría «vedado» para admin-ajax (primera coincidencia); el RFC 9309 dice permitido (patrón más largo)
    r = ReglasRobots(ROBOTS_RO, UA)
    assert r.permitido("/wp-admin/admin-ajax.php")
    assert r.permitido("/wp-admin/admin-ajax.php?action=x")
    assert not r.permitido("/wp-admin/options.php")
    assert r.permitido("/245427-2/")


def test_robots_ausente_o_vacio_no_veda_nada_y_403_veda_todo():
    assert ReglasRobots("", UA).permitido("/cualquier/cosa")
    assert not ReglasRobots("User-agent: *\nDisallow: /", UA).permitido("/x")
    # un grupo propio manda sobre el genérico
    r = ReglasRobots("User-agent: nlp-regulatorio-tesis\nDisallow: /privado/\n\nUser-agent: *\nDisallow: /", UA)
    assert r.permitido("/publico") and not r.permitido("/privado/a")
    # comodín y fin de cadena
    assert not ReglasRobots("User-agent: *\nDisallow: /*.pdf$", UA).permitido("/a/b.pdf")
    assert ReglasRobots("User-agent: *\nDisallow: /*.pdf$", UA).permitido("/a/b.pdf?x=1")


def test_fecha_es():
    assert fecha_es("sábado, 28 febrero 2015") == "2015-02-28"
    assert fecha_es("martes, 9 diciembre 2025") == "2025-12-09"
    assert fecha_es("29 de febrero de 2015") is None          # fecha imposible
    assert fecha_es("sin fecha") is None


def test_parsear_listado_extrae_edicion_fecha_paginas_url_y_paginacion():
    t, paginas = parsear_listado(TARJETA)
    assert paginas == 3 and len(t) == 1
    assert t[0]["numero"] == 2 and t[0]["fecha"] == "2015-02-28" and t[0]["paginas"] == 36 and t[0]["producto"] == "Índice"
    assert t[0]["url"].startswith("http://esacc.corteconstitucional.gob.ec/storage/api/v1/10_DWL_FL/") and t[0]["post_id"] == "301974"


def test_descubrir_meses_solo_toma_bloques_con_año():
    m = descubrir_meses(ARBOL)
    assert [(x["anio"], x["mes"], x["carpeta"], x["year_id"], x["mes_id"]) for x in m] == [(2015, 2, "1993", "1970", "1980"), (2015, 3, "1993", "1970", "1981")]


def test_indice_parsea_citas_del_ro_en_sus_variantes():
    from src.scraping.indice_ro import parsear_entrada
    a = parsear_entrada("Ley Orgánica de Telecomunicaciones. Tercer Spto. RO 439 miércoles 18 de febrero de 2015.")
    assert (a["tipo_edicion"], a["suplemento_orden"], a["numero_edicion"], a["fecha_publicacion"]) == ("suplemento", 3, 439, "2015-02-18")
    b = parsear_entrada("Refórmese el Reglamento General a la Ley Orgánica de Telecomunicaciones. Dcto. 126. R.O. Cuarto Spto. 508 martes 3 de agosto de 2021.")
    assert (b["tipo_edicion"], b["suplemento_orden"], b["numero_edicion"], b["fecha_publicacion"]) == ("suplemento", 4, 508, "2021-08-03")
    c = parsear_entrada("Expídese la Norma Técnica X. Res. ARCOTEL-2015-0818. RO 655 miércoles 23 de diciembre de 2015.")
    assert c["numero_norma"] == "ARCOTEL-2015-0818" and c["tipo_edicion"] == "registro_oficial" and c["numero_edicion"] == 655
    d = parsear_entrada("Ordenanza del Cantón Isidro Ayora. EE 1430 Viernes 23 de febrero de 2024.")
    assert d["tipo_edicion"] == "edicion_especial" and d["numero_edicion"] == 1430 and d["fecha_publicacion"] == "2024-02-23"
    e = parsear_entrada("Expídese algo. Edición Especial No. 261 jueves 5 de febrero de 2015.")
    assert e["tipo_edicion"] == "edicion_especial" and e["numero_edicion"] == 261
    assert parsear_entrada("Entrada sin ninguna fecha de publicación") is None
    assert parsear_entrada("Algo. Res. R.O. Segundo Spto. 121 viernes 5 de agosto de 2022.")["numero_norma"] == ""     # «R.O.» no es el número


def test_indice_emisor_de_encabezado_y_seleccion():
    from src.scraping.indice_ro import emisor_de_encabezado, motivo_seleccion, naturaleza
    assert emisor_de_encabezado("AGENCIA DE REGULACIÓN Y CONTROL DE LAS TELECOMUNICACIONES - ARCOTEL")[0] == "ARCOTEL"
    assert emisor_de_encabezado("AGENCIA DE REGULACIÓN Y CONTROL HIDROCARBURÍFERO")[0] == "otro"          # la ARCH no es ARCOTEL
    assert emisor_de_encabezado("MINISTERIO DE TELECOMUNICACIONES Y DE LA SOCIEDAD DE LA INFORMACIÓN")[0] == "MINTEL"
    assert emisor_de_encabezado("TELECOMUNICACIONES Y DE LA SOCIEDAD DE LA INFORMACIÓN")[0] == "MINTEL"    # encabezado partido en dos líneas
    for h in ("SUPERINTENDENCIA DE CONTROL DEL PODER DE MERCADO", "SUPERINTENDENCIA DE CONTROL DEL PODER DEL MERCADO",
              "SUPERINTENDENCIA DE COMPETENCIA ECONÓMICA", "COMPETENCIA ECONÓMICA", "JUNTA DE REGULACIÓN Y CONTROL DEL PODER DE MERCADO"):
        assert emisor_de_encabezado(h)[0] == "SCE", h
    assert emisor_de_encabezado("CONSEJO NACIONAL DE TELECOMUNICACIONES") == ("otro", "CONATEL")
    assert motivo_seleccion("ARCOTEL", "cualquier cosa") == "emisor"
    assert motivo_seleccion("otro", "Ley Orgánica de Telecomunicaciones") == "palabra_clave"
    assert motivo_seleccion("otro", "Expídese el Reglamento de tránsito") is None
    assert naturaleza("Expídese la Norma Técnica") == "general" and naturaleza("Se expide la Norma Técnica") == "general"
    assert naturaleza("Deléganse atribuciones al Coordinador") == "individual" and naturaleza("Remuévese del cargo") == "individual"


def test_indice_reconoce_el_suplemento_marcado_despues_de_la_fecha():
    from src.scraping.indice_ro import parsear_entrada
    a = parsear_entrada("Se modifica la Norma técnica X. Res. ARCOTEL-2025-0252. RO 161 martes 11 de noviembre de 2025. 6S")
    assert (a["tipo_edicion"], a["suplemento_orden"], a["numero_edicion"], a["fecha_publicacion"]) == ("suplemento", 6, 161, "2025-11-11")
    b = parsear_entrada("Se aprueba la reforma. Res. ARCOTEL-2025-0126. RO 106 miércoles 20 de agosto de 2025. S")
    assert b["tipo_edicion"] == "suplemento" and b["numero_edicion"] == 106
    c = parsear_entrada("Se expide algo. Res. X. RO 500 lunes 1 de junio de 2020.")
    assert c["tipo_edicion"] == "registro_oficial"                 # sin marca de suplemento


def test_indice_reconoce_el_suplemento_marcado_antes_de_la_cita():
    from src.scraping.indice_ro import parsear_entrada
    a = parsear_entrada("Se modifica la Norma técnica X. Res. ARCOTEL-2025-0252. 6S RO 161 martes 11 de noviembre de 2025.")
    assert (a["tipo_edicion"], a["suplemento_orden"], a["numero_edicion"], a["numero_norma"]) == ("suplemento", 6, 161, "ARCOTEL-2025-0252")
    assert not a["titulo"].endswith("6S")
    b = parsear_entrada("Se aprueba la reforma. Res. ARCOTEL-2025-0126. S RO 106 miércoles 20 de agosto de 2025.")
    assert b["tipo_edicion"] == "suplemento" and b["numero_edicion"] == 106 and b["suplemento_orden"] is None
    c = parsear_entrada("Expídese la Norma para ASIS. Res. X-2020-01. RO 100 lunes 1 de junio de 2020.")
    assert c["tipo_edicion"] == "registro_oficial"                  # un título que termina en «S» no es un suplemento
