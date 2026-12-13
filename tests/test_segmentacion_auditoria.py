"""Auditoría de integridad del texto: páginas sintéticas con una palabra por línea (PDF justificado) y membretes reales."""
from src.segmentacion_jerarquica import auditoria as A
from src.corpus.limpieza import detectar_boilerplate
from src.segmentacion_jerarquica.parser import construir_arbol

# Las líneas del cuerpo deben ser distintas entre páginas: la limpieza normaliza los dígitos, así que se usan palabras.
_GRIEGO = ["alfa", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
_ORDINAL = ["uno", "dos", "tres", "cuatro"]
_VERBO = ["sancionar", "regular", "controlar", "supervisar", "autorizar", "evaluar", "fiscalizar", "vigilar"]


def _pagina(n: int) -> str:
    """Membrete real arriba y pie abajo; cuerpo con una frase partida en una palabra por línea y relleno para que los bordes sean solo membretes."""
    g = _GRIEGO[n - 1]
    antes = [f"Texto {g} {o} del cuerpo de la norma redactado para ocupar el borde superior." for o in _ORDINAL]
    frase = ["La", "Agencia", "de", "Regulación", "y", "Control", "de", "las", f"Telecomunicaciones podrá {_VERBO[n - 1]} las infracciones graves."]
    despues = [f"Cierre {g} {o} de la página redactado para ocupar el borde inferior." for o in _ORDINAL[:3]]
    return "\n".join(["Registro Oficial Nº 439 - Miércoles 18 de febrero de 2015", *antes, f"Artículo {n}.- Facultad.", *frase, *despues,
                      "Pie de página institucional"])


PAGINAS = [_pagina(i) for i in range(1, 9)]


_SUJETO = "La Agencia de Regulación y Control de las Telecomunicaciones"
_PALABRAS_SUELTAS = {"de", "la", "las", "y", "agencia", "control", "regulación"}


def palabras_de(texto: str) -> list[str]:
    return texto.split()


def _una_linea(texto: str) -> str:
    return " ".join(texto.split())


def test_detectar_boilerplate_ya_no_elimina_palabras_de_parrafos_justificados():
    # Regresión de fix/limpieza-palabras-sueltas: antes «de», «la», «Agencia»… (una palabra por línea, en medio de la página) se declaraban membrete.
    norm = [A.normalizar_pagina(p) for p in PAGINAS]
    assert not (_PALABRAS_SUELTAS & detectar_boilerplate(norm))


def test_se_distinguen_membretes_reales_de_palabras_de_cuerpo():
    cls = A.clasificar_claves([A.normalizar_pagina(p) for p in PAGINAS])
    assert cls["cuerpo"] == set()                                   # ninguna palabra de cuerpo se elimina ya
    assert not (_PALABRAS_SUELTAS & cls["boiler"])
    assert any("registro oficial" in k for k in cls["membretes"])   # los membretes reales se siguen eliminando
    assert not (cls["cuerpo"] & cls["membretes"])


def test_el_texto_actual_conserva_el_sujeto_y_coincide_con_la_referencia():
    ref, _ = A.texto_referencia_marcado(PAGINAS)
    cur = A.texto_actual(PAGINAS)
    for verbo in ("sancionar", "regular", "controlar", "supervisar", "autorizar", "evaluar", "fiscalizar", "vigilar"):
        assert f"{_SUJETO} podrá {verbo}" in _una_linea(cur)
    assert A.MARCA not in ref                                       # no hay nada que marcar: la referencia no tiene palabras perdidas
    assert palabras_de(ref) == palabras_de(cur)
    assert A.consistente(ref, cur)
    assert "Registro Oficial" not in cur                            # el membrete real sí se elimina


def test_los_nodos_de_la_lot_conservan_el_sujeto_al_comienzo_de_la_oracion():
    cur = A.texto_actual(PAGINAS)
    arbol = construir_arbol(cur, "d")
    articulos = [n for n in arbol.nodos.values() if n.nivel == "articulo"]
    assert len(articulos) == 8
    assert all(_SUJETO + " podrá" in _una_linea(n.texto) for n in articulos)


def test_no_hay_eventos_de_perdida_del_sujeto():
    ref, _ = A.texto_referencia_marcado(PAGINAS)
    cur = A.texto_actual(PAGINAS)
    assert A.eventos_de_perdida(ref, cur) == []


def test_text_integrity_es_total_cuando_las_palabras_sueltas_se_conservan():
    r = A.auditar_texto("d", PAGINAS)
    ti = A.text_integrity(r["arbol_cur"], r["arbol_ref"])
    assert ti["n_nodos"] == 8 and ti["n_con_perdida"] == 0 and ti["text_integrity"] == 1.0
    assert ti["palabras_perdidas"] == 0 and ti["detalle"] == {}


def test_un_documento_sin_palabras_sueltas_tiene_integridad_total():
    paginas = [f"Registro Oficial Nº 1 - Miércoles 1 de enero de 2015\nArtículo {i}.- Objeto. Esta norma regula el servicio de telecomunicaciones.\nPie de página"
               for i in range(1, 9)]
    r = A.auditar_texto("d", paginas)
    ti = A.text_integrity(r["arbol_cur"], r["arbol_ref"])
    assert r["eventos"] == [] and ti["text_integrity"] == 1.0 and r["consistente"]


def test_los_nodos_del_parser_son_rebanadas_del_texto_limpio():
    cur = A.texto_actual(PAGINAS)
    a = construir_arbol(cur, "d")
    for n in a.nodos.values():
        assert n.texto == "\n".join(cur[x:y] for x, y in n.spans)


def test_numeracion_decimal_rangos_de_linea():
    t = "Art. 1.- Uno.- Texto:\n2. Lista:\n2.1. Primero.\n2.2. Segundo."
    a = construir_arbol(t, "d")
    rangos = A.rangos_de_linea_subnumeral(a, t)
    assert [t[i:j] for i, j in rangos] == ["2.1. Primero.", "2.2. Segundo."]
