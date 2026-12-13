"""Referencia manual: borrador, lectura de la revisión y comparación. Texto sintético."""
from src.segmentacion_jerarquica.parser import construir_arbol
from src.segmentacion_jerarquica.referencia import (a_referencia, borrador_markdown, comparar, leer_checklist,
                                                    nodos_en_alcance)

TEXTO = "\n".join([
    "TÍTULO I", "OBJETO",
    "Art. 1.- Objeto.- Esta norma regula el servicio.",
    "Art. 2.- Deberes.- El prestador deberá:",
    "1. Reportar:", "a) mensualmente;", "b) anualmente.",
    "2. Mantener registros.",
    "TÍTULO II", "SANCIONES",
    "Art. 3.- Sanciones.- Se sancionará el incumplimiento.",
])


def _arbol():
    return construir_arbol(TEXTO, "d")


def test_alcance_por_titulo():
    a = _arbol()
    assert [n.ruta for n in nodos_en_alcance(a, r"^TÍTULO I\b.*OBJETO")][:2] == ["Art. 1", "Art. 2"]
    assert [n.ruta for n in nodos_en_alcance(a, r"^TÍTULO II\b")] == ["Art. 3"]
    assert len(nodos_en_alcance(a)) == 7


def test_borrador_es_checklist_con_ids_lineas_y_banderas():
    md = borrador_markdown(_arbol(), TEXTO, ruta_texto="data/interim/textos/d.txt")
    assert "- [ ] `d/art-2/num-1/lit-a` Art. 2 > 1 > a) · L6 ·" in md
    assert "«Deberes»" in md and "## Nodos que faltan" in md
    assert md.count("- [ ] `") == 7


def test_leer_checklist_cuenta_ok_mal_sin_revisar_y_faltan():
    md = borrador_markdown(_arbol(), TEXTO, ruta_texto="x")
    md = md.replace("- [ ] `d/art-1`", "- [x] `d/art-1`").replace("- [ ] `d/art-2` ", "- [x] `d/art-2` ")
    md = md.replace("- [ ] `d/art-2/num-1` ", "- [!] `d/art-2/num-1` ")
    md = md.replace("· «Reportar:»", "· «Reportar:» => el numeral 1 empieza una línea antes")
    md += "- Art. 2 > 3 | falta el numeral 3 | empieza «Informar»\n"
    r = leer_checklist(md)
    assert r["correctos"] == ["d/art-1", "d/art-2"] and r["n_revisados"] == 3
    assert r["incorrectos"] == [("d/art-2/num-1", "el numeral 1 empieza una línea antes")]
    assert len(r["sin_revisar"]) == 4 and r["faltan"] == ["Art. 2 > 3 | falta el numeral 3 | empieza «Informar»"]
    assert abs(r["exactitud_borrador"] - 2 / 3) < 1e-9


def test_comparar_contra_si_mismo_es_perfecto():
    a = _arbol()
    r = comparar(a, a_referencia(a))
    assert (r["precision"], r["recall"], r["f1"], r["exactitud_padre"], r["exactitud_inicio"]) == (1, 1, 1, 1, 1)


def test_comparar_detecta_literal_en_el_padre_equivocado_y_omisiones():
    ref = a_referencia(_arbol())
    otro = construir_arbol("\n".join([
        "Art. 1.- Objeto.- Esta norma regula el servicio.",
        "Art. 2.- Deberes.- El prestador deberá:",
        "1. Reportar:",
        "2. Mantener registros.",
        "a) mensualmente;", "b) anualmente.",          # los literales quedan bajo el numeral 2
        "Art. 3.- Sanciones.- Se sancionará el incumplimiento.",
    ]), "d")
    r = comparar(otro, ref)
    assert ("literal", "Art. 2 > 1 > a)") in r["faltan"] and ("literal", "Art. 2 > 2 > a)") in r["sobran"]
    assert r["recall"] < 1 and r["precision"] < 1 and r["exactitud_padre"] == 1


def test_comparar_limita_el_alcance_a_los_articulos_de_la_referencia():
    a = _arbol()
    solo_titulo_2 = a_referencia(a, r"^TÍTULO II\b")
    r = comparar(a, solo_titulo_2)
    assert r["n_candidato"] == 1 and r["f1"] == 1
