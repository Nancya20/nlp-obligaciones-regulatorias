"""Borradores v2: heredan las marcas de los nodos que no cambian y señalan los nuevos o modificados."""
from src.segmentacion_jerarquica.parser import construir_arbol
from src.segmentacion_jerarquica.regenerar_borradores import arbol_a_huellas, leer_marcas, regenerar

TEXTO_ANTES = "Art. 1.- Uno.- Texto uno.\nArt. 2.- Dos.- Texto dos:\n2.1 Primero.\n2.2 Segundo."
TEXTO_AHORA = "Art. 1.- Uno.- Texto uno.\nArt. 2.- Dos.- Texto dos:\n2.1 Primero.\n2.2 Segundo.\nArt. 3.- Tres.- Texto tres."


def _md(arbol):
    return "\n".join(["## Árbol", "- [x] `d/art-1` Art. 1 · L1 · «Texto uno.»", "- [!] `d/art-2` Art. 2 · L2 · «Texto dos:» => alerta de integridad de texto",
                      "  - [x] `d/art-2/num-2.1` Art. 2 > 2.1 · L3 · «Primero.»", "", "## Nodos que faltan", ""])


def test_los_nodos_sin_cambios_heredan_la_marca_y_los_nuevos_o_modificados_se_senalan():
    antes = construir_arbol(TEXTO_ANTES, "d")
    ahora = construir_arbol(TEXTO_AHORA, "d")
    huellas = arbol_a_huellas(antes)
    huellas["d/art-1"]["texto"] = "otro texto"                      # simula un nodo cuyo texto cambió
    md, cont = regenerar("d", ahora, TEXTO_AHORA, _md(antes), huellas)
    lineas = {ln.split("`")[1]: ln for ln in md.splitlines() if ln.lstrip().startswith("- [")}
    assert lineas["d/art-2"].lstrip().startswith("- [!]") and "alerta de integridad de texto" in lineas["d/art-2"]       # alerta heredada con su comentario
    assert lineas["d/art-2/num-2.1"].lstrip().startswith("- [x]")
    assert "⚑MODIFICADO(texto)" in lineas["d/art-1"] and lineas["d/art-1"].lstrip().startswith("- [ ]")                 # su marca [x] no se hereda
    assert "⚑NUEVO" in lineas["d/art-3"]
    assert (cont["nuevos"], cont["modificados"], cont["heredados_x"], cont["heredados_alerta"]) == (2, 1, 1, 1)         # art-3 y 2.2 son nuevos


def test_los_nodos_de_la_validacion_que_ya_no_existen_se_listan_aparte():
    ahora = construir_arbol("Art. 1.- Uno.- Texto uno.", "d")
    md, cont = regenerar("d", ahora, "Art. 1.- Uno.- Texto uno.", _md(ahora), arbol_a_huellas(ahora))
    assert cont["eliminados"] == 2 and "`d/art-2/num-2.1`" in md.split("ya no existen")[1]


def test_leer_marcas_tolera_el_markdown_escapado():
    marcas = leer_marcas("\- \[x\] \`d/art-1\` Art. 1 · L1 · «Texto uno.»")
    assert marcas["d/art-1"]["marca"] == "x"


def test_el_tramo_por_articulos_incluye_descendientes_y_corta_en_el_ultimo():
    from src.segmentacion_jerarquica.referencia import nodos_en_alcance
    t = "Art. 1.- Uno.- Texto:\n1. Primero.\nArt. 2.- Dos.- Texto:\na) uno;\nArt. 3.- Tres.- Texto tres.\nArt. 4.- Cuatro.- Texto cuatro.\nDISPOSICIONES GENERALES\nPrimera: Texto."
    a = construir_arbol(t, "d")
    assert [n.ruta for n in nodos_en_alcance(a, articulos=("2", "3"))] == ["Art. 2", "Art. 2 > a)", "Art. 3"]
    assert [n.ruta for n in nodos_en_alcance(a, articulos=("1", "1"))] == ["Art. 1", "Art. 1 > 1"]


def test_el_encabezado_de_los_borradores_pide_revisar_donde_termina_cada_nodo():
    a = construir_arbol(TEXTO_AHORA, "d")
    from src.segmentacion_jerarquica.referencia import borrador_markdown
    assert "dónde TERMINA cada nodo" in borrador_markdown(a, TEXTO_AHORA, ruta_texto="x.txt")
    md, _ = regenerar("d", a, TEXTO_AHORA, _md(a), arbol_a_huellas(a))
    assert "TERMINA cada nodo" in md
    assert "final: sobra" in md
