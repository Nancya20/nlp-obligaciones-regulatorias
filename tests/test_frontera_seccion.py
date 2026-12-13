"""Frontera entre considerandos y parte dispositiva. Textos SINTÉTICOS inventados."""
from __future__ import annotations

from src.segment.frontera import frontera_resolutiva, reasignar_seccion
from src.segment.segmentador import segmentar


def _frags(texto: str) -> list[dict]:
    return segmentar(texto, [], lambda t: len(t.split()), 400, 0)


def _sec(texto: str, comienzo: str) -> str:
    """Sección del primer fragmento cuyo texto empieza por `comienzo`."""
    return next(f["seccion"] for f in _frags(texto) if f["texto"].startswith(comienzo))


BASE = "\n".join(["RESOLUCIÓN Nro. X-2024-0001", "La Directora Ejecutiva de la Agencia", "CONSIDERANDO:",
                  "Que, la Ley dispone que los prestadores deberán informar a la autoridad;",
                  "Que, es necesario regular el procedimiento de informes técnicos;",
                  "{formula}", "Artículo 1.- Los prestadores deberán presentar el informe anual.",
                  "Artículo 2.- La Dirección Ejecutiva emitirá la guía de presentación.", "Que, esta línea no es un considerando de la resolución."])


def test_la_formula_en_titulo_o_con_texto_cierra_los_considerandos():
    for formula in ("RESUELVE:", "Resuelve:", "Expide la siguiente resolución:", "ACUERDA:"):
        texto = BASE.format(formula=formula)
        linea, char, criterio = frontera_resolutiva(texto)
        assert criterio == "formula" and texto[char:].startswith(formula[:6])
        assert _sec(texto, "RESOLUCIÓN Nro.") == "considerandos" and _sec(texto, "La Directora") == "considerandos"      # lo anterior a la fórmula es preámbulo
        assert _sec(texto, "Que, la Ley dispone") == "considerandos" and _sec(texto, "Que, es necesario") == "considerandos"
        assert _sec(texto, "Los prestadores deberán presentar") == "dispositivo" and _sec(texto, "La Dirección Ejecutiva emitirá") == "dispositivo"


def test_el_cierre_no_se_reabre_con_un_que_posterior():
    assert _sec(BASE.format(formula="Resuelve:"), "Que, esta línea no es un") == "dispositivo"


def test_la_formula_al_final_de_la_linea_pone_la_frontera_en_la_linea_siguiente():
    texto = "\n".join(["CONSIDERANDO:", "Que, existe la necesidad de regular.", "En ejercicio de sus atribuciones, la Directora RESUELVE:", "Artículo 1.- Aprobar el procedimiento."])
    linea, char, criterio = frontera_resolutiva(texto)
    assert criterio == "formula_fin" and linea == 3 and texto[char:].startswith("Artículo 1")


def test_sin_formula_la_frontera_es_el_articulo_1_si_antes_hay_considerandos():
    texto = "\n".join(["CONSIDERANDO:", "Que, la norma exige un reglamento.", "Art. 130.- Cita de otra norma que no cierra los considerandos.", "Artículo 10.- Tampoco este.", "Artículo 1.- Objeto del reglamento."])
    linea, char, criterio = frontera_resolutiva(texto)
    assert criterio == "articulo_1" and linea == 4 and texto[char:].startswith("Artículo 1.-")
    assert frontera_resolutiva("\n".join(["CONSIDERANDO:", "Que, x.", "Artículo Primero.- Objeto."]))[2] == "articulo_1"
    assert frontera_resolutiva("\n".join(["CONSIDERANDO:", "Que, x.", "Artículo Único.- Aprobar."]))[2] == "articulo_1"


def test_sin_evidencia_de_considerandos_no_hay_frontera_y_todo_es_dispositivo():
    texto = "\n".join(["Artículo 1.- Objeto.", "Artículo 2.- Los prestadores deberán informar.", "Resuelve el Directorio la apelación presentada."])
    assert frontera_resolutiva(texto) == (None, None, None)
    assert {f["seccion"] for f in _frags(texto)} == {"dispositivo"}
    assert frontera_resolutiva("CONSIDERANDO:\nQue, x.\nTexto sin formula ni articulo uno.") == (None, None, None)


def test_la_funcion_solo_devuelve_posiciones_nunca_texto():
    r = frontera_resolutiva(BASE.format(formula="Resuelve:"))
    assert isinstance(r[0], int) and isinstance(r[1], int) and isinstance(r[2], str) and r[2] in {"formula", "formula_fin", "articulo_1"}


def test_reasignar_seccion_por_posicion_equivale_a_la_maquina_de_estados():
    texto = BASE.format(formula="Resuelve:")
    _, frontera, _ = frontera_resolutiva(texto)
    for f in _frags(texto):
        assert reasignar_seccion("dispositivo", f["char_start"], frontera) == f["seccion"], f["texto"][:30]
    assert reasignar_seccion("anexo", 5, 100) == "anexo" and reasignar_seccion("considerandos", 5, None) == "considerandos"
