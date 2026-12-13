"""Medición de los fallos de `articulo` del segmentador: solo texto sintético, sin tocar src/segment ni datos reales."""
from src.analysis.medicion_articulo_origen import cargar_variantes, comparar_documento

SEG = cargar_variantes()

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


def test_el_segmentador_actual_no_se_modifica_y_las_variantes_conservan_los_ids():
    r = comparar_documento(TEXTO, SEG, min_chars=20, min_palabras=3)
    assert r["ids_estables"] and r["n_frag"] >= 5


def test_cada_fallo_se_atribuye_a_su_variante():
    r = comparar_documento(TEXTO, SEG, min_chars=20, min_palabras=3)
    assert r["V1_frag"] >= 1        # el cuerpo bajo «Artículo 1.-» heredaba el 130 citado y pasa a llevar el 1
    assert r["V2_frag"] >= 1        # lo que sigue a la fórmula resolutiva sin rótulo ya no hereda el 130
    assert r["V3_frag"] >= 1        # los fragmentos de los considerandos dejan de llevar el 130 citado


def test_un_texto_sin_fallos_no_cambia():
    t = "Art. 1.- Objeto.- Esta norma regula el servicio de telecomunicaciones del país.\nArt. 2.- Plazo.- Los prestadores deberán reportar cada mes."
    r = comparar_documento(t, SEG, min_chars=20, min_palabras=3)
    assert (r["V1_frag"], r["V2_frag"], r["V3_frag"]) == (0, 0, 0) and r["ids_estables"]
