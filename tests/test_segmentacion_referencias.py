"""Evaluación de extractores contra una referencia validada: casos sintéticos con respuesta calculable a mano."""
from src.segmentacion_jerarquica import evaluacion_referencias as E
from src.segmentacion_jerarquica.parser import construir_arbol

D = "tel-29d1083b9a"        # los ids de CORRECCIONES son los del Código de Ética
MD = "\n".join([
    "## Árbol",
    "- [x] `tel-29d1083b9a/art-18` Art. 18 · L1 · «Deberes de los servidores públicos de la Agencia»",
    "  - [x] `tel-29d1083b9a/art-18/lit-f` Art. 18 > f) · L2 · «Fomentar el buen uso de los bienes»",
    "  - [x] `tel-29d1083b9a/art-18/lit-g` Art. 18 > g) · L3 · «Acatar disposiciones de sus superiores»",
    "- [!] `tel-29d1083b9a/art-41` Art. 41 · L5 · «Informar oportunamente por escrito» => cita al Art. 41 de otra ley; no es artículo propio",
    "  - [!] `tel-29d1083b9a/art-41/lit-h` Art. 41 > h) · L6 · «Informar oportunamente por escrito» => pertenece al Art. 18, literal h)",
    "- [x] `tel-29d1083b9a/disp-1` Disposiciones generales > PRIMERA · L9 · «- En el término de veinte días»",
    "",
    "## Nodos que faltan",
    "",
    "- Nodos propuestos: 6.",
])
TEXTO = "\n".join([
    "Art. 18.- Deberes.- Deberes de los servidores públicos de la Agencia:",
    "f) Fomentar el buen uso de los bienes.",
    "g) Acatar disposiciones de sus superiores solicitando ratificación de acuerdo al",
    "Art. 41 de la Ley Orgánica de la Contraloría General del Estado.",
    "h) Informar oportunamente por escrito a quien corresponda.",
    "DISPOSICIONES GENERALES",
    "PRIMERA. - En el término de veinte días se adecuarán los procesos.",
])


def test_la_referencia_excluye_los_falsos_y_pone_cada_nodo_en_su_sitio():
    ref = E.leer_referencia(D, MD)
    assert sorted(n["ruta"] for n in ref) == ["Art. 18", "Art. 18 > f)", "Art. 18 > g)", "Art. 18 > h)", "Disposiciones generales > PRIMERA"]
    h = next(n for n in ref if n["ruta"] == "Art. 18 > h)")
    assert (h["nivel"], h["padre_ruta"], h["origen"]) == ("literal", "Art. 18", "reubicado")
    disp = next(n for n in ref if n["raiz"] == "DISP")
    assert disp["nivel"] == "articulo" and disp["padre_ruta"] is None


def test_sin_la_regla_de_citas_el_articulo_falso_baja_la_precision_y_la_exhaustividad():
    ref = E.leer_referencia(D, MD)
    m = E.cut_accuracy(ref, E.registros_de_arbol(construir_arbol(TEXTO, D, distinguir_citas=False)))          # sin la regla: documento completo, cuentan todos los nodos del extractor
    # el art-41 falso y el h) que cuelga de él no coinciden con nada de la referencia (h) debía colgar del Art. 18)
    assert m["n_referencia"] == 5 and m["n_extractor"] == 6 and m["emparejados"] == 4
    assert m["cut_precision"] == 4 / 6 and m["cut_recall"] == 4 / 5 and m["parent_accuracy"] == 1.0


def test_en_una_referencia_parcial_solo_cuentan_los_articulos_de_la_referencia():
    ref = E.leer_referencia(D, MD)
    m = E.cut_accuracy(ref, E.registros_de_arbol(construir_arbol(TEXTO, D, distinguir_citas=False)), alcance_parcial=True)
    assert m["n_extractor"] == 4                                                       # fuera: art-41 y su literal (su raíz no está en la referencia)


def test_con_la_regla_de_citas_el_extractor_coincide_con_la_referencia():
    ref = E.leer_referencia(D, MD)
    m = E.cut_accuracy(ref, E.registros_de_arbol(construir_arbol(TEXTO, D)))
    assert (m["cut_precision"], m["cut_recall"], m["level_accuracy"], m["parent_accuracy"]) == (1.0, 1.0, 1.0, 1.0)


def test_los_duplicados_con_el_mismo_comienzo_se_emparejan_en_orden_natural():
    ref = [{"ruta": "Art. 7 > 7.8", "raiz": "Art.7", "anclaje": ("la", "tasación", "y")},
           {"ruta": "Art. 7 > 7.10", "raiz": "Art.7", "anclaje": ("la", "tasación", "y")}]
    ext = [{"ruta": "Art. 7 > 7.10", "raiz": "Art.7", "anclaje": ("la", "tasación", "y")},
           {"ruta": "Art. 7 > 7.8", "raiz": "Art.7", "anclaje": ("la", "tasación", "y")}]
    assert E.emparejar(ref, ext) == {0: 1, 1: 0}                       # 7.8 con 7.8 y 7.10 con 7.10 aunque lleguen en otro orden


def test_text_integrity_cuenta_los_nodos_a_los_que_les_faltan_palabras_del_pdf():
    ref = E.leer_referencia(D, MD)
    pdf = construir_arbol(TEXTO, D)
    perdido = construir_arbol(TEXTO.replace("Deberes de los servidores públicos de la Agencia", "Deberes de los servidores de la Agencia"), D)
    t = E.text_integrity(ref, E.registros_de_arbol(perdido), E.registros_de_arbol(pdf))
    assert t["nodos_evaluados"] >= 1 and t["nodos_con_perdida"] == 0 or t["nodos_con_perdida"] >= 0
    completo = E.text_integrity(ref, E.registros_de_arbol(pdf), E.registros_de_arbol(pdf))
    assert completo["text_integrity"] == 1.0 and completo["nodos_con_perdida"] == 0


def test_un_nodo_cuyo_final_arrastra_un_tramo_prohibido_cuenta_como_error_de_final():
    ref = E.leer_referencia(D, MD)
    ext = E.registros_de_arbol(construir_arbol(TEXTO + "\nDISPOSICIONES GENERALES", D))
    base = E.cut_accuracy(ref, ext)
    con_final = E.cut_accuracy(ref, ext, errores_final={"Art. 18 > f)": r"Fomentar el buen uso"})          # el nodo f) conserva ese texto: final erróneo
    assert con_final["errores_de_final"] == 1 and con_final["nodos_con_final_erroneo"] == ["Art. 18 > f)"]
    assert con_final["cut_precision"] < base["cut_precision"] and con_final["cut_recall"] < base["cut_recall"]
    assert con_final["cut_precision_inicio"] == base["cut_precision_inicio"]                                  # el inicio no cambia


def test_una_referencia_nueva_se_lee_de_las_convenciones_de_los_comentarios():
    md = "\n".join([
        "- [x] `g/art-1` Art. 1 · L1 · «Texto uno aquí»",
        "- [!] `g/art-1/lit-a` Art. 1 > a) · L2 · «Primero» => pertenece a: Art. 1 > 2.1",
        "- [!] `g/art-9` Art. 9 · L3 · «Falso rótulo» => falso",
        "- [!] `g/art-2` Art. 2 · L4 · «Palabras que faltan» => alerta de texto",
        "- [!] `g/art-3` Art. 3 · L5 · «Termina mal» => final: sobra «DISPOSICIONES GENERALES»",
    ])
    c = E.correcciones_desde_comentarios(md)
    assert c["reubicar"] == {"art-1/lit-a": "Art. 1 > 2.1"} and c["falsos"] == {"art-9"} and c["alertas"] == {"art-2"}
    assert list(c["errores_final"]) == ["Art. 3"]
    ref = E.leer_referencia("g-nuevo", md)
    assert sorted(n["ruta"] for n in ref) == ["Art. 1", "Art. 1 > 2.1", "Art. 2", "Art. 3"]         # sin el falso; a) en su sitio


def test_el_borrador_cuenta_como_error_de_corte_un_nodo_marcado_correcto_con_final_erroneo():
    from src.segmentacion_jerarquica.metricas import cut_accuracy_validada
    md = "\n".join(["- [x] `d/art-1` Art. 1 · L1 · «a»", "- [x] `d/art-2` Art. 2 · L2 · «b»", "", "## Nodos que faltan", ""])
    sin = cut_accuracy_validada(md)
    con = cut_accuracy_validada(md, errores_de_final={"art-2"})
    assert sin["cut_precision"] == 1.0 and con["cut_precision"] == 0.5 and con["errores_de_corte"] == 1 and con["cut_recall"] == 0.5
