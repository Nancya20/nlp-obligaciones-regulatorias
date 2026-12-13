"""cut_accuracy y text_integrity: casos sintéticos con respuesta calculable a mano."""
from src.segmentacion_jerarquica.metricas import cut_accuracy, cut_accuracy_borrador
from src.segmentacion_jerarquica.parser import construir_arbol
from src.segmentacion_jerarquica.referencia import a_referencia, borrador_markdown

TEXTO = "\n".join([
    "Art. 1.- Uno.- Texto:",
    "2. Lista:",
    "2.1. Primero:",
    "a) uno;",
    "b) dos.",
    "2.2. Segundo.",
    "Art. 2.- Dos.- Otro texto.",
])


def test_un_arbol_contra_su_propia_referencia_es_perfecto():
    a = construir_arbol(TEXTO, "d")
    m = cut_accuracy(a, a_referencia(a))
    assert (m["cut_precision"], m["cut_recall"], m["cut_f1"], m["parent_accuracy"], m["start_accuracy"]) == (1.0, 1.0, 1.0, 1.0, 1.0)


def test_un_nodo_con_el_padre_equivocado_baja_precision_y_exhaustividad_pero_no_el_padre_de_los_demas():
    a = construir_arbol(TEXTO, "d")
    ref = a_referencia(a)
    # la referencia dice que a) y b) cuelgan del numeral 2 y no de 2.1: el nodo propuesto (ruta con 2.1) no coincide con ninguno
    for r in ref:
        if r["ruta"].endswith("a)") or r["ruta"].endswith("b)"):
            r["ruta"] = r["ruta"].replace("2 > 2.1 > ", "2 > ")
            r["padre_ruta"] = "Art. 1 > 2"
    m = cut_accuracy(a, ref)
    assert m["coinciden"] == m["n_referencia"] - 2 and m["cut_precision"] < 1 and m["cut_recall"] < 1
    assert m["parent_accuracy"] == 1.0


def test_un_nodo_que_falta_baja_solo_la_exhaustividad():
    a = construir_arbol(TEXTO, "d")
    ref = a_referencia(a) + [{"nivel": "numeral", "ruta": "Art. 2 > 1", "padre_ruta": "Art. 2", "char_start": 0}]
    m = cut_accuracy(a, ref)
    assert m["cut_precision"] == 1.0 and m["cut_recall"] == (len(ref) - 1) / len(ref)


def test_el_comienzo_se_mide_con_tolerancia():
    a = construir_arbol(TEXTO, "d")
    ref = a_referencia(a)
    ref[0]["char_start"] += 3
    assert cut_accuracy(a, ref)["start_accuracy"] < 1.0
    assert cut_accuracy(a, ref, tolerancia_chars=3)["start_accuracy"] == 1.0


def test_el_borrador_sin_marcas_no_da_cifras():
    a = construir_arbol(TEXTO, "d")
    md = borrador_markdown(a, TEXTO, ruta_texto="x.txt")
    m = cut_accuracy_borrador(md)
    assert m["n_revisados"] == 0 and m["cut_precision_borrador"] is None and m["n_sin_revisar"] > 0


def test_el_borrador_marcado_da_precision_y_exhaustividad_estimadas():
    a = construir_arbol(TEXTO, "d")
    lineas = borrador_markdown(a, TEXTO, ruta_texto="x.txt").splitlines()
    salida, vistos = [], 0
    for ln in lineas:
        if ln.lstrip().startswith("- [ ] `"):
            vistos += 1
            ln = ln.replace("- [ ]", "- [x]" if vistos != 3 else "- [!]", 1)
        salida.append(ln)
    md = "\n".join(salida) + "\n- Art. 2 > 1 | falta el numeral 1 | empieza «x»\n"
    m = cut_accuracy_borrador(md.replace("## Árbol", "## Árbol", 1) + "")
    assert m["n_incorrectos"] == 1 and m["n_correctos"] == vistos - 1
    assert m["cut_precision_borrador"] == (vistos - 1) / vistos


def _md(lineas, faltan=()):
    return "\n".join(["## Árbol", "", *lineas, "", "## Nodos que faltan", "", *faltan, ""])


def test_cut_accuracy_validada_separa_alertas_falsos_errores_de_padre_y_de_corte():
    from src.segmentacion_jerarquica.metricas import cut_accuracy_validada
    md = _md(["- [x] `d/art-1` Art. 1 · L1 · «a»"] * 3 + [
        "- [!] `d/art-2` Art. 2 · L2 · «b» => inicio del corte no coincide con el PDF; revisar texto inicial",     # alerta de texto
        "- [!] `d/art-3/lit-a` Art. 3 > a) · L3 · «c» => pertenece al numeral 2.1",                                  # error de padre
        "- [!] `d/art-4` Art. 4 · L4 · «d» => el corte es antes",                                                    # error de corte
        "- [!] `d/art-41` Art. 41 · L5 · «e» => cita al Art. 41 de otra ley; no es artículo propio"],               # nodo falso
        faltan=["- Art. 3 > 2.1 | falta el subnumeral | empieza «x»", "Nodos del borrador revisados: 7 (nota, no es un nodo)"])
    m = cut_accuracy_validada(md, alertas_de_texto={"art-2"})
    assert (m["n_propuestos"], m["n_correctos"], m["alertas_de_texto"], m["nodos_falsos"], m["errores_de_padre"], m["errores_de_corte"], m["n_faltan"]) == (7, 3, 1, 1, 1, 1, 1)
    assert m["n_referencia"] == (7 - 1) + 1                         # los falsos no cuentan; los faltantes sí
    assert m["cut_precision"] == 4 / 7
    assert m["cut_recall"] == 4 / 7
    assert m["boundary_precision"] == (7 - 1 - 1) / 7
    assert m["parent_accuracy"] == 4 / 5


def test_el_lector_reconoce_un_borrador_reescrito_por_un_editor_de_markdown():
    from src.segmentacion_jerarquica.referencia import desescapar_markdown, leer_checklist
    escapado = "\- \[x\] \`d/art-1\` Art. 1\n    - [!] \`d/art-1/num-1\` Art. 1 > 1 => pertenece al 2\n\n## Nodos que faltan**\n\n- Art. 1 > 2 | falta"
    assert "- [x] `d/art-1`" in desescapar_markdown(escapado)
    c = leer_checklist(escapado)
    assert c["correctos"] == ["d/art-1"] and [i for i, _ in c["incorrectos"]] == ["d/art-1/num-1"] and len(c["faltan"]) == 1


def test_el_titulo_de_faltantes_en_negrita_se_reconoce():
    from src.segmentacion_jerarquica.referencia import leer_checklist
    md = "- [x] `d/art-1` Art. 1\n\n**## Nodos que faltan**\n\n- [!] FALTA: Art. 1 > 2.1 | falta\n- [!] FALTA: Art. 1 > 2.2 | falta\n"
    assert len(leer_checklist(md)["faltan"]) == 2
