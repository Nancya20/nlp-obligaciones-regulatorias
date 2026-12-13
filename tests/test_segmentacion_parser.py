"""Parser jerárquico: solo texto sintético."""
from src.segmentacion_jerarquica.parser import construir_arbol

TEXTO = "\n".join([
    "RESUELVE:",
    "TÍTULO I",
    "DISPOSICIONES GENERALES",
    "Art. 1.- Objeto.- Esta norma regula el servicio.",
    "Art. 2.- Obligaciones.- El prestador deberá:",
    "1. Reportar la información, así:",
    "a) mensualmente a la Agencia;",
    "b) anualmente al Ministerio.",
    "2. Mantener los registros.",
    "Art. 3.- Prohibiciones.- Se prohíbe:",
    "a) cortar el servicio;",
    "b) cobrar dos veces.",
    "Este párrafo cierra el artículo.",
    "DISPOSICIÓN TRANSITORIA PRIMERA.- El prestador se adecuará en quince días.",
])


def _arbol():
    return construir_arbol(TEXTO, "doc")


def test_jerarquia_y_rutas():
    a = _arbol()
    rutas = [n.ruta for n in a.recorrer() if n.nivel != "norma"]
    assert rutas == ["Art. 1", "Art. 2", "Art. 2 > 1", "Art. 2 > 1 > a)", "Art. 2 > 1 > b)", "Art. 2 > 2",
                     "Art. 3", "Art. 3 > a)", "Art. 3 > b)", "DISPOSICIÓN TRANSITORIA PRIMERA"]
    assert a.nodos["doc/art-2/num-1"].parent_id == "doc/art-2"
    assert a.nodos["doc/art-2/num-1/lit-a"].parent_id == "doc/art-2/num-1"
    assert a.nodos["doc/art-3/lit-a"].parent_id == "doc/art-3"


def test_offsets_apuntan_al_texto_sin_etiqueta_ni_titulo():
    a = _arbol()
    n = a.nodos["doc/art-1"]
    assert n.titulo == "Objeto" and n.texto == "Esta norma regula el servicio."
    assert TEXTO[n.char_start:n.spans[0][1]] == n.texto
    assert a.nodos["doc/art-2/num-1/lit-b"].texto == "anualmente al Ministerio."


def test_contexto_de_encabezado_con_nombre_en_linea_siguiente():
    n = _arbol().nodos["doc/art-1"]
    assert n.contexto["titulo"] == "TÍTULO I DISPOSICIONES GENERALES"


def test_parrafo_final_se_pega_al_ultimo_literal_y_queda_marcado():
    n = _arbol().nodos["doc/art-3/lit-b"]       # sin sangría no se sabe si cierra el literal o el artículo
    assert n.texto == "cobrar dos veces.\nEste párrafo cierra el artículo."
    assert "posible_cierre_de_articulo" in n.banderas


def test_continuacion_de_literal_en_minuscula_no_se_marca():
    a = construir_arbol("Art. 1.- Uno.- T:\na) primera parte\ny sigue aquí.", "d")
    n = a.nodos["d/art-1/lit-a"]
    assert n.texto == "primera parte\ny sigue aquí." and "posible_cierre_de_articulo" not in n.banderas


def test_disposicion_es_nivel_articulo_con_tipo_unidad():
    d = _arbol().nodos["doc/disp-1"]
    assert d.nivel == "articulo" and d.tipo_unidad == "disposicion" and d.texto == "El prestador se adecuará en quince días."


def test_char_fin_cubre_el_subarbol():
    a = _arbol()
    art2 = a.nodos["doc/art-2"]
    assert art2.char_fin >= a.nodos["doc/art-2/num-2"].char_fin
    assert art2.char_fin <= a.nodos["doc/art-3"].char_start


def test_salto_de_literal_y_numeracion_reiniciada_se_marcan():
    t = "Art. 1.- Uno.- Texto:\na) uno;\nc) tres.\nArt. 2.- Dos.- Texto:\n1. uno\n2. dos\n1. otra lista"
    a = construir_arbol(t, "d")
    assert "salto_literal" in a.nodos["d/art-1/lit-c"].banderas
    assert "numeracion_reiniciada" in a.nodos["d/art-2/num-1~2"].banderas


def test_numeral_1_dentro_de_literal_se_absorbe():
    t = "Art. 1.- Uno.- Texto:\n1. primero\na) literal con subitems:\n1. subitem absorbido"
    a = construir_arbol(t, "d")
    assert "subenumeracion_absorbida" in a.nodos["d/art-1/num-1/lit-a"].banderas
    assert "1. subitem absorbido" in a.nodos["d/art-1/num-1/lit-a"].texto
    assert [n.nivel for n in a.recorrer()] == ["norma", "articulo", "numeral", "literal"]


def test_articulo_repetido_no_pisa_al_anterior():
    t = "Art. 1.- Uno.- A.\nArt. 1.- Uno.- B."
    a = construir_arbol(t, "d")
    assert "id_duplicado" in a.nodos["d/art-1~2"].banderas and a.nodos["d/art-1"].texto == "A."


def test_preambulo_queda_en_la_norma():
    t = "Vistos los antecedentes de la norma.\nArt. 1.- Uno.- A."
    a = construir_arbol(t, "d")
    assert a.raiz.texto == "Vistos los antecedentes de la norma."
    assert a.raiz.char_fin >= a.nodos["d/art-1"].char_fin


TEXTO_SUELTO = "\n".join([
    "CAPÍTULO I", "GENERALIDADES",
    "Artículo 1.-", "Objetivo. -", "Establecer y promover los principios éticos.",
    "Artículo 2.-", "Ámbito de aplicación. - Las disposiciones son obligatorias.",
    "Artículo 3.-", "Texto sin título del artículo tres:",
    "1. Primero.", "a) uno;", "b) dos.",
])


def test_rotulo_suelto_es_un_articulo_con_su_titulo_y_su_cuerpo():
    a = construir_arbol(TEXTO_SUELTO, "d")
    assert [n.ruta for n in a.articulos()] == ["Art. 1", "Art. 2", "Art. 3"]
    a1, a2, a3 = a.nodos["d/art-1"], a.nodos["d/art-2"], a.nodos["d/art-3"]
    assert (a1.titulo, a2.titulo, a3.titulo) == ("Objetivo", "Ámbito de aplicación", None)
    assert a1.texto == "Establecer y promover los principios éticos."          # el título no entra en el texto
    assert a2.texto == "Las disposiciones son obligatorias."                  # título y cuerpo en la misma línea
    assert a3.texto == "Texto sin título del artículo tres:"
    assert all("rotulo_suelto" in n.banderas for n in (a1, a2, a3))
    assert a1.contexto["capitulo"].startswith("CAPÍTULO I")
    for n in (a1, a2, a3):
        assert TEXTO_SUELTO[n.spans[0][0]:n.spans[0][1]] == n.texto.split("\n")[0]       # los offsets apuntan al cuerpo, no al título


def test_numerales_y_literales_cuelgan_del_articulo_de_rotulo_suelto():
    a = construir_arbol(TEXTO_SUELTO, "d")
    assert [n.ruta for n in a.recorrer() if n.nivel in ("numeral", "literal")] == ["Art. 3 > 1", "Art. 3 > 1 > a)", "Art. 3 > 1 > b)"]
    assert a.nodos["d/art-3/num-1"].parent_id == "d/art-3"


def test_articulo_con_rotulo_y_texto_en_la_misma_linea_no_cambia():
    a = construir_arbol("Art. 1.- Objeto.- Texto uno.\nArt. 2.- Plazo.- Texto dos.", "d")
    assert [n.titulo for n in a.articulos()] == ["Objeto", "Plazo"] and all("rotulo_suelto" not in n.banderas for n in a.articulos())


TEXTO_CONSIDERANDOS = "\n".join([
    "EL DIRECTORIO DE LA AGENCIA",
    "CONSIDERANDO:",
    "Que, el Código Orgánico dispone en su Art. 130.- Facultad normativa.- Las agencias emitirán la normativa necesaria;",
    "Que, mediante Artículo 2.- se estableció el régimen de transición:",
    "1. primero;",
    "a) literal citado.",
    "Artículo 7.-",
    "Texto citado de otra norma.",
    "RESUELVE:",
    "Artículo 1.-",
    "Objetivo. -",
    "Establecer los principios.",
    "Art. 2.- Ámbito.- Se aplica a todos los servidores.",
])


def test_lo_anterior_a_la_formula_resolutiva_es_contexto_y_no_genera_articulos():
    a = construir_arbol(TEXTO_CONSIDERANDOS, "d")
    assert [n.ruta for n in a.articulos()] == ["Art. 1", "Art. 2"]
    assert not [n for n in a.recorrer() if n.nivel in ("numeral", "literal")]          # las listas citadas tampoco son nodos
    assert "Art. 130.- Facultad normativa" in a.raiz.texto and "Texto citado de otra norma." in a.raiz.texto
    assert all(n.seccion_acto == "dispositivo" for n in a.articulos())
    assert a.nodos["d/art-1"].texto == "Establecer los principios."


def test_una_formula_sin_considerandos_antes_no_borra_articulos():
    t = "Art. 1.- Objeto.- Texto uno.\nArt. 2.- Plazo.- Texto dos.\nRESUELVE:\nArt. 3.- Otro.- Texto tres."
    assert [n.ruta for n in construir_arbol(t, "d").articulos()] == ["Art. 1", "Art. 2", "Art. 3"]


def test_los_considerandos_citados_siguen_cubiertos_por_las_invariantes():
    from src.segmentacion_jerarquica.invariantes import verificar
    a = construir_arbol(TEXTO_CONSIDERANDOS, "d")
    an, r = verificar(a, TEXTO_CONSIDERANDOS)
    assert not [x for x in an if x.tipo == "linea_sin_nodo"], an


TEXTO_DECIMAL = "\n".join([
    "Art. 36.- Tipos de Servicios.- Se definen como tales:",
    "1. Servicios de telecomunicaciones: son los que se soportan sobre redes.",
    "2. Servicios de radiodifusión: son los que transmiten señales:",
    "2.1. Servicios abiertos: de libre recepción:",
    "a) Radiodifusión sonora: comprende audio y datos;",
    "b) Radiodifusión de televisión: comprende señales audiovisuales.",
    "2.2. Servicios por suscripción: solo reciben quienes suscriben un contrato.",
    "3. Otros servicios que la Agencia defina.",
])


def test_subnumerales_decimales_cuelgan_del_numeral_y_los_literales_del_subnumeral():
    a = construir_arbol(TEXTO_DECIMAL, "d")
    assert [n.ruta for n in a.recorrer() if n.nivel != "norma"] == [
        "Art. 36", "Art. 36 > 1", "Art. 36 > 2", "Art. 36 > 2 > 2.1", "Art. 36 > 2 > 2.1 > a)", "Art. 36 > 2 > 2.1 > b)",
        "Art. 36 > 2 > 2.2", "Art. 36 > 3"]
    assert a.nodos["d/art-36/num-2/sub-2.1"].nivel == "subnumeral" and a.nodos["d/art-36/num-2/sub-2.1"].parent_id == "d/art-36/num-2"
    assert a.nodos["d/art-36/num-2/sub-2.1/lit-a"].parent_id == "d/art-36/num-2/sub-2.1"
    assert a.nodos["d/art-36/num-2/sub-2.2"].texto == "Servicios por suscripción: solo reciben quienes suscriben un contrato."


def test_ruta_jerarquica_es_una_lista_de_etiquetas_como_texto():
    a = construir_arbol(TEXTO_DECIMAL, "d")
    assert a.nodos["d/art-36"].ruta_jerarquica == ["36"]
    assert a.nodos["d/art-36/num-2"].ruta_jerarquica == ["36", "2"]
    assert a.nodos["d/art-36/num-2/sub-2.1/lit-a"].ruta_jerarquica == ["36", "2", "2.1", "a"]
    assert a.raiz.ruta_jerarquica == []
    assert all(isinstance(e, str) for n in a.nodos.values() for e in n.ruta_jerarquica)
    assert a.a_dict()["nodos"][4]["ruta_jerarquica"] == ["36", "2", "2.1"]


def test_2_10_no_es_2_1_y_las_etiquetas_son_cadenas():
    lineas = ["Art. 1.- Uno.- Texto:", "2. Lista decimal:"] + [f"2.{k}. Elemento {k} de la lista." for k in range(1, 11)]
    a = construir_arbol("\n".join(lineas), "d")
    subs = [n for n in a.recorrer() if n.nivel == "subnumeral"]
    assert [n.etiqueta for n in subs] == [f"2.{k}" for k in range(1, 11)]
    assert all(isinstance(n.etiqueta, str) for n in subs)
    assert "d/art-1/num-2/sub-2.10" in a.nodos and "d/art-1/num-2/sub-2.1" in a.nodos
    assert a.nodos["d/art-1/num-2/sub-2.10"].texto == "Elemento 10 de la lista." and a.nodos["d/art-1/num-2/sub-2.1"].texto == "Elemento 1 de la lista."
    assert a.nodos["d/art-1/num-2/sub-2.10"].ruta_jerarquica == ["1", "2", "2.10"]
    assert not any("salto_subnumeracion" in n.banderas for n in subs)


def test_subnumerales_de_segundo_nivel_cuelgan_del_subnumeral():
    t = "Art. 1.- Uno.- Texto:\n2. Lista:\n2.1. Primero:\n2.1.1. Primero del primero.\n2.1.2. Segundo del primero.\n2.2. Segundo."
    a = construir_arbol(t, "d")
    assert a.nodos["d/art-1/num-2/sub-2.1/sub-2.1.1"].parent_id == "d/art-1/num-2/sub-2.1"
    assert a.nodos["d/art-1/num-2/sub-2.1/sub-2.1.2"].ruta_jerarquica == ["1", "2", "2.1", "2.1.2"]
    assert a.nodos["d/art-1/num-2/sub-2.2"].parent_id == "d/art-1/num-2"


def test_un_numero_decimal_al_comienzo_de_un_parrafo_no_es_subnumeral_si_no_es_plausible():
    t = "Art. 1.- Uno.- Texto:\n1. Capacidad:\n1.500 usuarios por nodo como máximo.\n2.1. Sin numeral dos previo.\n3.5 Mbps de velocidad mínima."
    a = construir_arbol(t, "d")
    assert not [n for n in a.recorrer() if n.nivel == "subnumeral"]
    assert "1.500 usuarios por nodo como máximo." in a.nodos["d/art-1/num-1"].texto


def test_un_salto_pequeno_de_subnumeracion_se_marca_y_uno_grande_no_se_acepta():
    t = "Art. 1.- Uno.- Texto:\n2. Lista:\n2.1. Primero.\n2.3. Tercero sin segundo.\n2.9. Muy lejos."
    a = construir_arbol(t, "d")
    assert [n.etiqueta for n in a.recorrer() if n.nivel == "subnumeral"] == ["2.1", "2.3"]
    assert "salto_subnumeracion" in a.nodos["d/art-1/num-2/sub-2.3"].banderas


def test_el_texto_de_subnumerales_queda_cubierto_por_las_invariantes():
    from src.segmentacion_jerarquica.invariantes import verificar
    a = construir_arbol(TEXTO_DECIMAL, "d")
    an, r = verificar(a, TEXTO_DECIMAL)
    assert r["subnumeral"] == 2 and not [x for x in an if x.tipo == "linea_sin_nodo"], an


TEXTO_REGLAMENTO_7 = "\n".join(
    ["Art. 7.- Prestación a través de terminales.- Los prestadores deberán:"]
    + [f"7.{k} Obligación número {k} que cumplirá el prestador." for k in range(1, 9)]
    + ["7.9 En cada sitio donde se ubique un terminal deberá colocar un rótulo con:",
       "a) Los datos generales del prestador.", "b) El número asignado.", "g) Cualquier otra información útil.",
       "7.10 La tasación se efectuará por tiempo real de uso.",
       "Art. 8.- Otro.- Texto."])


def test_numeracion_con_prefijo_igual_al_articulo_son_numerales_no_subnumerales():
    a = construir_arbol(TEXTO_REGLAMENTO_7, "r")
    hijos = [n for n in a.recorrer() if n.parent_id == "r/art-7"]
    assert [(n.nivel, n.etiqueta) for n in hijos] == [("numeral", f"7.{k}") for k in range(1, 11)]
    assert all(isinstance(n.etiqueta, str) for n in hijos)
    assert not [n for n in a.recorrer() if n.nivel == "subnumeral"]


def test_los_literales_cuelgan_del_7_9_y_el_7_10_es_independiente_del_literal_g():
    a = construir_arbol(TEXTO_REGLAMENTO_7, "r")
    assert [n.parent_id for n in a.recorrer() if n.nivel == "literal"] == ["r/art-7/num-7.9"] * 3
    n10 = a.nodos["r/art-7/num-7.10"]
    assert n10.parent_id == "r/art-7" and n10.texto == "La tasación se efectuará por tiempo real de uso."
    assert a.nodos["r/art-7/num-7.9/lit-g"].texto == "Cualquier otra información útil."
    assert a.nodos["r/art-7/num-7.9/lit-g"].ruta_jerarquica == ["7", "7.9", "g"]


def test_7_10_no_es_7_1_ni_2_10_es_2_1_los_ids_y_las_rutas_los_distinguen():
    a = construir_arbol(TEXTO_REGLAMENTO_7, "r")
    assert "r/art-7/num-7.1" in a.nodos and "r/art-7/num-7.10" in a.nodos
    assert a.nodos["r/art-7/num-7.1"].texto != a.nodos["r/art-7/num-7.10"].texto
    assert a.nodos["r/art-7/num-7.10"].ruta == "Art. 7 > 7.10" and a.nodos["r/art-7/num-7.1"].ruta == "Art. 7 > 7.1"


def test_la_misma_numeracion_con_otro_articulo_es_subnumeral_y_con_el_numero_del_articulo_es_numeral():
    como_subnumeral = construir_arbol("Art. 36.- Tipos.- Texto:\n2. Lista:\n2.1. Primero:\n2.10x", "d")
    assert [n.nivel for n in como_subnumeral.recorrer() if n.etiqueta == "2.1"] == ["subnumeral"]
    como_numeral = construir_arbol("Art. 2.- Tipos.- Texto:\n2.1 Primero:\n2.2 Segundo.", "d")
    assert [(n.nivel, n.parent_id) for n in como_numeral.recorrer() if n.etiqueta == "2.1"] == [("numeral", "d/art-2")]


def test_si_el_articulo_tiene_un_numeral_con_el_numero_del_prefijo_prima_el_subnumeral():
    a = construir_arbol("Art. 2.- Tipos.- Texto:\n1. Uno.\n2. Dos:\n2.1. Primero.\n2.2. Segundo.", "d")
    assert [(n.nivel, n.parent_id) for n in a.recorrer() if n.etiqueta in ("2.1", "2.2")] == [("subnumeral", "d/art-2/num-2")] * 2


TEXTO_DISPOSICIONES = "\n".join([
    "Art. 1.- Objeto.- Texto del artículo uno.",
    "Art. 2.- Fin.- Último artículo de la norma.",
    "DISPOSICIONES GENERALES",
    "Primera: Texto de la disposición general primera.",
    "DISPOSICIONES TRANSITORIAS",
    "Primera.- Texto de la disposición transitoria primera.",
    "DISPOSICIÓN DEROGATORIA",
    "ÚNICA. - Deróguese la resolución anterior.",
])


def test_las_disposiciones_registran_su_seccion_y_no_ensucian_el_nodo_anterior():
    a = construir_arbol(TEXTO_DISPOSICIONES, "d")
    assert "DISPOSICIONES" not in a.nodos["d/art-2"].texto and a.nodos["d/art-2"].texto == "Último artículo de la norma."
    disp = [n for n in a.articulos() if n.tipo_unidad == "disposicion"]
    assert [n.contexto["disposiciones"] for n in disp] == ["General", "Transitoria", "Derogatoria"]
    assert [n.ruta for n in disp] == ["Disposiciones generales > Primera", "Disposiciones transitorias > Primera", "Disposición derogatoria > ÚNICA"]
    assert len({n.ruta for n in disp}) == 3                                   # dos «Primera» pero rutas distintas


def test_el_guion_tras_la_etiqueta_de_una_disposicion_no_es_texto():
    a = construir_arbol(TEXTO_DISPOSICIONES, "d")
    assert a.nodos["d/disp-3"].texto == "Deróguese la resolución anterior."


def test_las_disposiciones_no_heredan_el_capitulo_anterior():
    t = "CAPÍTULO V\nDE LA DIRECCIÓN\nArt. 1.- Objeto.- Texto.\nDISPOSICIONES GENERALES\nPrimera: Texto de la disposición."
    a = construir_arbol(t, "d")
    assert a.nodos["d/art-1"].contexto.get("capitulo", "").startswith("CAPÍTULO V")
    assert "capitulo" not in a.nodos["d/disp-1"].contexto


TEXTO_CITA = "\n".join([
    "Art. 18.- Deberes.- Los servidores deberán:",
    "f) Fomentar el buen uso de los bienes.",
    "g) Acatar disposiciones de sus superiores solicitando ratificación por escrito de acuerdo al",
    "Art. 41 de la Ley Orgánica de la Contraloría General del Estado.",
    "h) Informar oportunamente por escrito a quien corresponda.",
    "i) Suscribir el Acuerdo de Adhesión.",
    "Art. 19.- Otros.- Texto del artículo diecinueve.",
])


def test_sin_la_regla_de_citas_una_cita_al_comienzo_de_linea_crea_un_articulo_falso():
    a = construir_arbol(TEXTO_CITA, "e", distinguir_citas=False)
    assert "e/art-41" in a.nodos and [n.etiqueta for n in a.recorrer() if n.ruta.startswith("Art. 41 >")] == ["h", "i"]


def test_por_defecto_la_cita_es_texto_del_literal_y_h_e_i_cuelgan_del_art_18():
    a = construir_arbol(TEXTO_CITA, "e")                                   # la regla de citas está activada por defecto
    assert "e/art-41" not in a.nodos
    assert "Art. 41 de la Ley Orgánica de la Contraloría General del Estado." in a.nodos["e/art-18/lit-g"].texto
    assert [n.parent_id for n in a.recorrer() if n.etiqueta in ("h", "i")] == ["e/art-18"] * 2
    assert [n.etiqueta for n in a.articulos()] == ["18", "19"]


def test_activarla_explicitamente_equivale_al_valor_por_defecto():
    a, b = construir_arbol(TEXTO_CITA, "e"), construir_arbol(TEXTO_CITA, "e", distinguir_citas=True)
    assert [n.id for n in a.recorrer()] == [n.id for n in b.recorrer()] and [n.texto for n in a.recorrer()] == [n.texto for n in b.recorrer()]


def test_los_dos_sentidos_coinciden_cuando_no_hay_citas():
    a, b = construir_arbol(TEXTO_REGLAMENTO_7, "r"), construir_arbol(TEXTO_REGLAMENTO_7, "r", distinguir_citas=False)
    assert [(n.id, n.texto) for n in a.recorrer()] == [(n.id, n.texto) for n in b.recorrer()]


def test_la_regla_de_citas_no_toca_articulos_propios():
    from src.segmentacion_jerarquica.citas import es_cita_de_articulo
    assert es_cita_de_articulo("Art. 41 de la Ley Orgánica de la Contraloría.", "g) Acatar disposiciones de acuerdo al", 18)[0]
    assert es_cita_de_articulo("Art. 41 del Código Civil.", "texto que no cierra", 18)[0]
    assert not es_cita_de_articulo("Art. 19.- Otros.- Texto.", "i) Suscribir el Acuerdo de Adhesión.", 18)[0]       # con puntuación
    assert not es_cita_de_articulo("Art. 19.- Otros.- Texto.", "g) Acatar disposiciones de acuerdo al", 18)[0]       # con puntuación aunque la previa no cierre
    assert not es_cita_de_articulo("Artículo 5 Ámbito", "CAPÍTULO I DISPOSICIONES GENERALES", 4)[0]                  # sin puntuación pero tras un título en mayúsculas
    assert not es_cita_de_articulo("Artículo 5 Ámbito", "Texto del artículo anterior.", 4)[0]
    assert "rompe_la_secuencia" in es_cita_de_articulo("Art. 41 de la Ley.", "algo", 18)[1]
