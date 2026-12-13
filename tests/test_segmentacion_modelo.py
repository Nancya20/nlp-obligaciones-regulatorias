import pytest

from src.segmentacion_jerarquica.modelo import ArbolNorma, Nodo, Vigencia, VigenciaInvalida


def test_vigencia_nace_vacia_y_valida():
    v = Vigencia()
    v.validar()
    assert v.a_dict() == {"version": None, "fecha_publicacion": None, "fecha_vigencia_desde": None,
                          "estado_vigencia": "desconocida", "reformas": [], "derogatorias": []}


def test_vigencia_con_datos_validos():
    Vigencia(version="2021-08", fecha_publicacion="2015-02-18", estado_vigencia="reformada",
             reformas=[{"norma_reformadora": "Ley X", "fecha": "2021-08-01"}]).validar()


@pytest.mark.parametrize("v", [
    Vigencia(estado_vigencia="vigentisima"),
    Vigencia(fecha_publicacion="18/02/2015"),
    Vigencia(version="  "),
    Vigencia(estado_vigencia="reformada", reformas=[{"fecha": "2021-08-01"}]),
    Vigencia(estado_vigencia="desconocida", derogatorias=[{"norma_derogante": "Ley Y"}]),
    Vigencia(estado_vigencia="reformada", reformas=["texto"]),
])
def test_vigencia_invalida(v):
    with pytest.raises(VigenciaInvalida):
        v.validar()


def test_arbol_recorre_en_preorden_y_serializa():
    r = Nodo("d", "norma", None, None, [(0, 3)], "abc", "", char_fin=10, hijos=["d/a1", "d/a2"])
    a1 = Nodo("d/a1", "articulo", "1", "d", [(4, 6)], "xy", "Art. 1", char_fin=7, hijos=["d/a1/n1"])
    n1 = Nodo("d/a1/n1", "numeral", "1", "d/a1", [(6, 7)], "z", "Art. 1 > 1", char_fin=7)
    a2 = Nodo("d/a2", "articulo", "2", "d", [(8, 10)], "uv", "Art. 2", char_fin=10)
    arbol = ArbolNorma("d", {n.id: n for n in (r, a1, n1, a2)}, "d", 10)
    assert [n.id for n in arbol.recorrer()] == ["d", "d/a1", "d/a1/n1", "d/a2"]
    assert [n.etiqueta for n in arbol.articulos()] == ["1", "2"]
    arbol.validar()
    assert arbol.a_dict()["nodos"][1]["vigencia"]["estado_vigencia"] == "desconocida"
