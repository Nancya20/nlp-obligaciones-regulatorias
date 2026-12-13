import pytest

from src.dedup.casi_duplicados import agrupar
from src.guard import TestAccessError, autorizar_test
from src.segment.heuristica_modal import detectar
from src.segment.segmentador import dividir_oraciones, es_candidato, segmentar


def _cnt(t):  # contador de tokens de prueba: 1 token por palabra
    return len(t.split())


def _seg(texto, max_tokens=512):
    return segmentar(texto, [{"pagina": 1}] * 50, _cnt, max_tokens, 0)


def test_no_corta_en_abreviaturas_ni_en_articulo():
    t = "Conforme al Art. 12 de la Ley, el Sr. Director del D.M. de Quito deberá informar. La ARCOTEL podrá sancionar."
    oraciones = [t[a:b] for a, b in dividir_oraciones(t)]
    assert len(oraciones) == 2
    assert oraciones[1].startswith("La ARCOTEL")


def test_articulo_quita_etiqueta_y_titulo_y_conserva_offsets():
    texto = "Art. 5.- Objeto.- Los prestadores deberán reportar sus indicadores cada trimestre a la ARCOTEL."
    f = _seg(texto)
    assert len(f) == 1
    assert f[0]["articulo"] == "5" and f[0]["nivel"] == "articulo"
    assert texto[f[0]["char_start"]:f[0]["char_end"]] == f[0]["texto"]
    assert f[0]["texto"].startswith("Los prestadores")


def test_literales_apuntan_a_su_oracion_introductoria():
    texto = ("Art. 7.- Los prestadores deberán presentar lo siguiente:\n"
             "a) El nombre completo del representante legal de la empresa;\n"
             "b) El registro único de contribuyentes vigente y actualizado.")
    f = _seg(texto)
    assert f[0]["termina_en_dos_puntos"]
    assert f[1]["nivel"] == "literal" and f[1]["lead_in_ord"] == 0
    assert f[2]["lead_in_ord"] == 0


def test_fragmenta_por_limite_de_tokens_conservando_offsets():
    texto = "Los prestadores deberán " + "; ".join(f"cumplir la obligación número {i} del reglamento vigente" for i in range(30)) + "."
    f = _seg(texto, max_tokens=40)
    assert len(f) > 1 and all(x["fragmentado"] for x in f)
    assert all(texto[x["char_start"]:x["char_end"]] == x["texto"] for x in f)
    assert all(_cnt(x["texto"]) <= 40 for x in f)


def test_secciones_considerandos_dispositivo_y_anexo():
    texto = ("RESOLUCIÓN Nro. ARCOTEL-2026-0001\nCONSIDERANDO:\n"
             "Que, la Constitución de la República dispone que el espectro radioeléctrico es un recurso estratégico del Estado;\n"
             "RESUELVE:\nArt. 1.- Expedir la siguiente norma técnica para el despliegue de redes aéreas de telecomunicaciones.\n"
             "ANEXO 1\nLos prestadores deberán identificar cada cable con una etiqueta de color según el servicio.")
    sec = {f["texto"][:12]: f["seccion"] for f in _seg(texto)}
    assert sec["Que, la Cons"] == "considerandos"
    assert sec["Expedir la s"] == "dispositivo"
    assert sec["Los prestado"] == "anexo"


def test_considerandos_sin_encabezado_se_cierran_en_el_primer_articulo():
    texto = ("Que, es necesario simplificar los trámites que deben efectuar los ciudadanos ante la administración pública.\n"
             "Art. 1.- Objeto.- Este Código regula el ejercicio de la función administrativa de los organismos públicos.")
    f = _seg(texto)
    assert f[0]["seccion"] == "considerandos" and f[1]["seccion"] == "dispositivo"


def test_filtro_de_candidatos():
    assert es_candidato("Los prestadores deberán reportar sus indicadores a la ARCOTEL.", 40, 6)[0]
    assert not es_candidato("CAPÍTULO SEGUNDO DE LAS OBLIGACIONES GENERALES", 40, 6)[0]
    assert not es_candidato("Objeto de la norma ........ 12", 10, 3)[0]


def test_heuristica_modal():
    assert detectar("Los operadores deberán reportar sus indicadores.")["heur_modal"] == "obligacion"
    assert detectar("Se prohíbe la cesión de la concesión sin autorización.")["heur_modal"] == "prohibicion"
    assert detectar("La ARCOTEL podrá suspender el servicio.")["heur_modal"] == "potestad"
    assert detectar("El usuario podrá presentar reclamos.")["heur_modal"] == "permiso"
    assert detectar("Para efectos de la presente norma se entiende por operador al titular.")["heur_modal"] == "constitutiva"
    assert detectar("Quito, a la fecha de la firma electrónica del documento.")["heur_modal"] == "ninguna"


def test_heuristica_modal_no_se_podra_es_prohibicion_no_permiso():
    # Caso R7 del manual (annotation/propuestas_reglas_sujeto.md): "No se podrá..." es la negación de "podrá" y
    # debe leerse PROHIBICION; antes de la corrección, "no podra" sin el "se" intercalado no matcheaba el patrón
    # de prohibición y "podra" suelto sí matcheaba el de permiso, así que el caso base quedaba mal clasificado.
    fragmento_r7 = ("No se podrá aplicar dicha implementación de manera retroactiva, a solicitudes que se "
                    "encuentren en trámite a la fecha de entrada en aplicación de la implementación.")
    assert detectar(fragmento_r7)["heur_modal"] == "prohibicion"
    assert detectar("No se podrán ceder los derechos derivados del título habilitante.")["heur_modal"] == "prohibicion"
    assert detectar("No se deberá exceder el plazo establecido en el contrato.")["heur_modal"] == "prohibicion"
    # el contraejemplo del propio R7 (sujeto expreso con "a"): sigue siendo prohibición, no debe romperse
    assert detectar("Se prohíbe a los gobiernos autónomos descentralizados dar en préstamo sus fondos.")["heur_modal"] == "prohibicion"
    # sin negación, "podrá" solo sigue siendo permiso (no queremos que la corrección lo capture de más)
    assert detectar("El usuario podrá solicitar la portabilidad de su número.")["heur_modal"] == "permiso"


def test_dedup_exacto_y_casi_duplicado_pero_no_similar_distinto():
    base = "Los prestadores del servicio deberán reportar mensualmente a la agencia de regulación sus indicadores de calidad del servicio prestado"
    textos = [base, base.upper(), base + " en el plazo previsto", "El usuario podrá presentar reclamos por escrito ante la empresa operadora dentro del término legal establecido para el efecto"]
    grupo, st = agrupar(textos, k=3, umbral=0.8, num_perm=128, bandas=16, max_bucket=100, semilla=1)
    assert grupo[0] == grupo[1] >= 0            # exacto tras normalizar
    assert grupo[2] == grupo[0]                 # casi-duplicado
    assert grupo[3] == -1
    assert st["duplicados_exactos"] == 1


def test_guardia_del_test():
    autorizar_test("candidatos", "fase1_inventario")
    with pytest.raises(TestAccessError):
        autorizar_test("candidatos", "entrenamiento")
    with pytest.raises(TestAccessError):
        autorizar_test("data/gold/test_v1", "fase2_muestreo", gold=True)
    autorizar_test("data/gold/test_v1", "eval_final", gold=True)
