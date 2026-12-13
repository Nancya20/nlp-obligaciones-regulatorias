import pandas as pd

from src.corpus.ro_match import claves, emparejar


def test_claves_de_numero_en_sus_formas():
    assert ("ARCOTEL", 2025, 277) in claves("arcotel-2025-0277_redes_comunitarias.pdf")
    assert ("ARCOTEL", 2018, 716) in claves("Resolucion-ARCOTEL-2018-0716 (1).pdf")
    assert ("ARCOTEL", 2020, 51) in claves("Informe Jurídico No. ARCOTEL-CJDA-2020-0051")
    assert ("ARCOTEL", 2017, 858) in claves("Res. 0858-ARCOTEL-2017")
    assert ("ARCOTEL-DIR", 2017, 5, 4) in claves("Res. 05-04-ARCOTEL-2017")              # Directorio: resolución 05 de la sesión 04
    assert ("ARCOTEL-DIR", 2026, 3, 2) in claves("RES-03-02SO-ARCOTEL-2026-13022026.pdf")   # «SO» = sesión ordinaria
    assert ("MINTEL", 2019, 12) in claves("Acuerdo Nro. MINTEL-MINTEL-2019-0012")
    # la numeración de MINTEL se reinicia por unidad: el mismo año y secuencia en unidades distintas NO son la misma norma
    assert claves("MINTEL-MINTEL-2026-0001") == {("MINTEL", 2026, 1)} and claves("MINTEL-CGJ-2026-0001-R") == {("MINTEL-CGJ", 2026, 1)}
    assert claves("MINTEL-STAP-2026-0001-R") == {("MINTEL-STAP", 2026, 1)} and claves("MINTELSTAP-2025-0002-R") == {("MINTEL-STAP", 2025, 2)}
    assert not (claves("MINTEL-CGJ-2026-0001-R") & claves("MINTEL-MINTEL-2026-0001"))
    assert ("SCE", 2019, 12) in claves("Resolución SCPM-DS-2019-012")
    assert claves("Ley Orgánica de Telecomunicaciones") == set()


def test_emparejar_usa_la_fecha_mas_antigua_y_no_confunde_normas():
    docs = pd.DataFrame({"nombre": ["arcotel-2025-0277_redes_comunitarias.pdf", "otra_cosa.pdf"], "numero": ["ARCOTEL-2025-0277", None], "man_numero": [None, None]})
    normas = [{"numero_norma": "ARCOTEL-2025-0277", "titulo": "Expídese la Norma Técnica", "fecha_publicacion": "2025-12-15", "numero_edicion": 800},
              {"numero_norma": "", "titulo": "Se reforma la Resolución 05-04-ARCOTEL-2017", "fecha_publicacion": "2018-06-19", "numero_edicion": 265},
              {"numero_norma": "ARCOTEL-2025-0277", "titulo": "Rectificación", "fecha_publicacion": "2026-01-10", "numero_edicion": 810},
              {"numero_norma": "ARCOTEL-2025-0278", "titulo": "Otra", "fecha_publicacion": "2025-12-16", "numero_edicion": 801}]
    m = emparejar(docs, normas)
    assert list(m) == [0] and m[0]["fecha_publicacion"] == "2025-12-15" and m[0]["numero_edicion"] == 800


def test_el_titulo_que_cita_otra_norma_no_genera_emparejamiento():
    docs = pd.DataFrame({"nombre": ["RESOLUCIÓN-05-04-ARCOTEL-2017.pdf"], "numero": [None], "man_numero": [None]})
    normas = [{"numero_norma": "", "titulo": "Se reforma la Resolución 05-04-ARCOTEL-2017", "fecha_publicacion": "2018-06-19", "numero_edicion": 265}]
    assert emparejar(docs, normas) == {}


def test_fecha_del_indice_incoherente_con_la_del_documento_no_se_aplica():
    from src.run_fase1 import preparar_docs
    base = dict(dominio="telecom", doc_id="x", procesado=True, origen="documentacion_local", tipo_documento="norma", jerarquia="resolucion",
                menciona_norma_tecnica=False, alcance_acto="general", fecha_ro=None, fecha_ro_confianza=None, man_numero=None, subtipo_scraping=None,
                autoridad_emisora="", man_clase=None, emisor="ARCOTEL", n_candidatos=10, numero="ARCOTEL-2025-0277")
    normas = [{"numero_norma": "ARCOTEL-2025-0277", "titulo": "x", "fecha_publicacion": "2026-01-06", "numero_edicion": 197, "tipo_edicion": "registro_oficial"}]
    ok = preparar_docs(pd.DataFrame([dict(base, nombre="a.pdf", fecha_efectiva="2025-12-01")]), "2024-12-31", "2026-01-01", ro_normas=normas)
    assert ok.en_indice_ro.tolist() == [True] and ok.lo_c[0] == pd.Timestamp("2026-01-06")               # publicada 36 días después de firmarse: se acepta
    antes = preparar_docs(pd.DataFrame([dict(base, nombre="b.pdf", fecha_efectiva="2026-03-01")]), "2024-12-31", "2026-01-01", ro_normas=normas)
    assert antes.en_indice_ro.tolist() == [False] and "vs fecha del documento" in antes.ro_conflicto[0]     # publicada ANTES de firmarse: conflicto
    lejos = preparar_docs(pd.DataFrame([dict(base, nombre="c.pdf", fecha_efectiva="2024-06-01")]), "2024-12-31", "2026-01-01", ro_normas=normas)
    assert lejos.en_indice_ro.tolist() == [False]                                                        # más de 400 días después: conflicto


def test_una_norma_que_reforma_una_norma_interna_hereda_su_naturaleza_por_el_indice():
    from src.corpus.ro_match import es_interna_por_indice, indexar_normas
    normas = [{"numero_norma": "MINTEL-MINTEL-2024-0032", "titulo": "Se expide el Reglamento Interno de Administración del Talento Humano. Acdo. MINTEL-MINTEL-2024-0032", "fecha_publicacion": "2025-01-31"},
              {"numero_norma": "MINTEL-MINTEL-2026-0003", "titulo": "Se reforma el Acuerdo Ministerial No. MINTELMINTEL-2024-0032 de 28 de diciembre de 2024. Acdo. MINTEL-MINTEL-2026-0003", "fecha_publicacion": "2026-03-23"},
              {"numero_norma": "MINTEL-MINTEL-2026-0006", "titulo": "Se emite la Reglamentación para la planificación de proyectos financiados con la contribución del 1 % de la LOT. Acdo. MINTEL-MINTEL-2026-0006", "fecha_publicacion": "2026-06-16"},
              {"numero_norma": "MINTEL-STAP-2026-0001-R", "titulo": "Reglamento para regular la creación y el funcionamiento de la Mesa Técnica del Sector Postal. Res. MINTEL-STAP-2026-0001-R", "fecha_publicacion": "2026-04-29"}]
    idx = indexar_normas(normas)
    assert es_interna_por_indice(normas[0], idx)                       # el propio título lo dice
    assert es_interna_por_indice(normas[1], idx)                       # cita el acuerdo de talento humano: hereda
    assert not es_interna_por_indice(normas[2], idx) and not es_interna_por_indice(normas[3], idx)


def test_el_numero_propio_sale_de_la_cola_acdo_de_mintel_aunque_el_campo_este_vacio():
    from src.corpus.ro_match import claves, numero_propio
    n = {"numero_norma": "", "titulo": "Se expide la Estrategia para el Fomento del Desarrollo y Uso Ético y Responsable de la Inteligencia Artificial en el Ecuador. ACDO. MINTEL-MINTEL-2025-0030"}
    assert claves(numero_propio(n)) == {("MINTEL", 2025, 30)}
