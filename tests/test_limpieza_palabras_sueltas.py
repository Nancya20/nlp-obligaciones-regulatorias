"""La limpieza no debe eliminar como «membrete» las palabras sueltas de un párrafo justificado en columnas estrechas.

Casos sintéticos (siempre) y una regresión sobre la LOT real (se omite si no está la caché de extracción): el texto limpio de la LOT debe coincidir con la referencia validada
por la autora, es decir, conservar las palabras del PDF y quitar solo los dos membretes reales del Registro Oficial.
"""
import gzip
import json
import re
from pathlib import Path

import pytest

from src.corpus.limpieza import construir_texto_limpio, detectar_boilerplate, normalizar_pagina

_GRIEGO = ["alfa", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
_ORDINAL = ["uno", "dos", "tres", "cuatro"]
_VERBO = ["sancionar", "regular", "controlar", "supervisar", "autorizar", "evaluar", "fiscalizar", "vigilar"]


def _pagina(n: int) -> str:
    """Membrete real arriba y pie abajo; cuerpo con una frase partida en una palabra por línea y relleno para que los bordes sean solo membretes."""
    g = _GRIEGO[n - 1]
    antes = [f"Texto {g} {o} del cuerpo de la norma redactado para ocupar el borde superior." for o in _ORDINAL]
    frase = ["La", "Agencia", "de", "Regulación", "y", "Control", "de", "las", f"Telecomunicaciones podrá {_VERBO[n - 1]} las infracciones graves."]
    despues = [f"Cierre {g} {o} de la página redactado para ocupar el borde inferior." for o in _ORDINAL[:3]]
    return "\n".join(["Registro Oficial Nº 439 - Miércoles 18 de febrero de 2015", *antes, f"Artículo {n}.- Facultad.", *frase, *despues, "Pie de página institucional"])


PAGINAS = [_pagina(i) for i in range(1, 9)]


def test_las_palabras_sueltas_del_cuerpo_ya_no_se_eliminan():
    texto, _ = construir_texto_limpio(PAGINAS)
    assert texto.count("La Agencia de Regulación y Control de las Telecomunicaciones podrá") == 8


def test_los_membretes_reales_si_se_siguen_eliminando():
    texto, _ = construir_texto_limpio(PAGINAS)
    assert "Registro Oficial" not in texto
    claves = detectar_boilerplate([normalizar_pagina(p) for p in PAGINAS])
    assert len(claves) == 2 and any("registro oficial" in k for k in claves) and any("pie de página" in k for k in claves)   # encabezado y pie, ambos en el borde
    assert not {"de", "la", "las", "y", "agencia", "control", "regulación"} & claves


def test_un_membrete_que_no_esta_en_el_borde_no_se_elimina():
    """Una línea repetida en todas las páginas pero siempre en medio de la página (no en las 3 primeras ni en las 3 últimas) es texto, no membrete."""
    def pagina(g: str) -> str:
        propias = [f"Línea {k} propia de la página {g} redactada para que no se repita en ninguna otra." for k in range(1, 5)]
        return "\n".join([*propias, "Aviso institucional repetido", *[f"Cierre {k} propio de la página {g} redactado para el borde inferior." for k in range(1, 5)]])
    texto, _ = construir_texto_limpio([pagina(g) for g in _GRIEGO])
    assert texto.count("Aviso institucional repetido") == 8


def test_un_documento_corto_no_detecta_membretes():
    assert detectar_boilerplate(["a\nb", "a\nb"]) == set()


_CACHE_LOT = Path("data/interim/cache_extraccion/2df5d0ca101193c92ac743f2b90fb8cf9f000a7b3fd92629f8fe42fc4e3b34dd.json.gz")


@pytest.mark.skipif(not _CACHE_LOT.exists(), reason="requiere la caché de extracción de la LOT (data/interim)")
def test_regresion_el_texto_de_la_lot_coincide_con_la_referencia_validada():
    raw = json.load(gzip.open(_CACHE_LOT, "rt", encoding="utf-8"))["paginas"]
    texto, _ = construir_texto_limpio(raw)
    # solo se eliminan los dos membretes reales del Registro Oficial (las 13 «palabras de cuerpo» que se perdían ya no)
    claves = detectar_boilerplate([normalizar_pagina(p) for p in raw])
    assert len(claves) == 2 and all("registro oficial" in k for k in claves)
    # las 28 705 palabras de la referencia (PDF sin membretes ni numeración de página)
    assert len(texto.split()) == 28705
    # el sujeto de las atribuciones de la Agencia se conserva: todas las apariciones del PDF están en el texto limpio
    frase = re.compile(r"La\s+Agencia\s+de\s+Regulación\s+y\s+Control\s+de\s+las\s+Telecomunicaciones")
    assert len(frase.findall(" ".join(texto.split()))) == len(frase.findall(" ".join(" ".join(p.split()) for p in raw))) == 41
    # Art. 37, confirmado contra el PDF por la autora: el sujeto vuelve a estar delante de «Telecomunicaciones podrá otorgar»
    assert "Artículo 37.- Títulos Habilitantes.\nLa Agencia de Regulación y Control de las Telecomunicaciones podrá otorgar los siguientes títulos habilitantes:" in texto
