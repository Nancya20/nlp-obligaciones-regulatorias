"""`articulo` de los fragmentos de la Fase 1: rótulos sueltos y citas en considerandos. Solo texto sintético."""
from src.segment.segmentador import segmentar

TEXTO = "\n".join([
    "CONSIDERANDO:",
    "Que, el Código dispone lo siguiente sobre la facultad normativa de las agencias de regulación:",
    "Art. 130.- Facultad normativa.- Las agencias emitirán la normativa que corresponda;",
    "Que, la Agencia debe establecer los lineamientos de conducta para sus servidores públicos.",
    "RESUELVE:",
    "Se dispone lo siguiente a las unidades administrativas competentes de la Agencia.",
    "Artículo 1.-",
    "Objetivo. -",
    "Establecer y promover los principios éticos que deberán cumplir los servidores de la Agencia.",
    "Art. 2.- Ámbito.- Las disposiciones de este código son de cumplimiento obligatorio para los servidores.",
])


def _frags(texto=TEXTO):
    return segmentar(texto, [], lambda t: len(t.split()), 480, 32)


def _articulo_de(frags, trozo):
    return next(f["articulo"] for f in frags if trozo in f["texto"])


def test_el_cuerpo_bajo_un_rotulo_suelto_lleva_ese_articulo():
    assert _articulo_de(_frags(), "Establecer y promover los principios") == "1"


def test_lo_anterior_a_la_formula_resolutiva_no_lleva_articulo_citado():
    f = _frags()
    assert _articulo_de(f, "Las agencias emitirán") is None
    assert _articulo_de(f, "lineamientos de conducta") is None


def test_lo_que_sigue_a_la_formula_sin_rotulo_no_hereda_la_cita():
    assert _articulo_de(_frags(), "unidades administrativas competentes") is None


def test_los_articulos_propios_siguen_igual():
    assert _articulo_de(_frags(), "cumplimiento obligatorio") == "2"


def test_una_formula_sin_considerandos_antes_no_borra_articulos():
    t = "Art. 1.- Objeto.- Esta norma regula el servicio de telecomunicaciones del país entero.\nRESUELVE:\nArt. 2.- Plazo.- Los prestadores reportarán cada mes la información."
    f = _frags(t)
    assert _articulo_de(f, "regula el servicio") == "1" and _articulo_de(f, "reportarán cada mes") == "2"


def test_los_cortes_y_ids_no_cambian_respecto_del_segmentador_anterior():
    from src.analysis.medicion_articulo_origen import cargar_variantes
    antes = cargar_variantes()["actual"](TEXTO, [], lambda t: len(t.split()), 480, 32)
    ahora = _frags()
    assert [(f["char_start"], f["char_end"]) for f in antes] == [(f["char_start"], f["char_end"]) for f in ahora]
