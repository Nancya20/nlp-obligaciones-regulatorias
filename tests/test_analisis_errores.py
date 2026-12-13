"""Análisis de errores por instancia (Fase 12): clasificación de discrepancias, atribución a OCR, agrupación y
registro de causa/observación/validación humana. Todo con casos sintéticos verificables a mano."""
from __future__ import annotations

import pytest

from src.eval import analisis_errores as E


def test_tarea_a_marca_aciertos_y_errores_de_clasificacion():
    frag_ids = ["f1", "f2", "f3", "f4"]
    y = ["OBLIGACION", "PROHIBICION", "PERMISO", "NINGUNA"]
    p = ["OBLIGACION", "NINGUNA", "PERMISO", "NINGUNA"]
    df = E.clasificar_errores_tarea_a(frag_ids, y, p)
    assert df.set_index("frag_id").tipo_error.tolist() == ["ACIERTO", "ERROR_CLASIFICACION", "ACIERTO", "ACIERTO"]
    assert (df.tipo_error == "ERROR_CLASIFICACION").sum() == 1


def test_tarea_a_categoria_incorrecta_es_columna_aparte_del_tipo_error():
    frag_ids = ["f1", "f2"]
    y = p = ["OBLIGACION", "OBLIGACION"]                          # tipo deóntico acertado en los dos
    cat_true = ["REPORTE", "CALIDAD"]
    cat_pred = ["REPORTE", "INFRAESTRUCTURA"]                     # f2 tiene categoría distinta
    df = E.clasificar_errores_tarea_a(frag_ids, y, p, cat_true, cat_pred).set_index("frag_id")
    assert (df.tipo_error == "ACIERTO").all()                     # el tipo deóntico no se ve afectado
    assert df.loc["f1", "categoria_incorrecta"] == False and df.loc["f2", "categoria_incorrecta"] == True  # noqa: E712 (numpy.bool_, no bool nativo)


def test_tarea_a_rechaza_clase_fuera_del_catalogo():
    with pytest.raises(ValueError):
        E.clasificar_errores_tarea_a(["f1"], ["OTRA_NO_DEFINIDA"], ["OBLIGACION"])


def test_tarea_a_rechaza_largos_distintos():
    with pytest.raises(ValueError):
        E.clasificar_errores_tarea_a(["f1", "f2"], ["OBLIGACION"], ["OBLIGACION", "NINGUNA"])


def test_tarea_b_acierto_extraccion_parcial_falso_positivo_y_falso_negativo():
    # gold: SUJETO[0,10) y PLAZO[20,30) -- pred: SUJETO[0,10) exacto, PLAZO[22,30) solapa pero no exacto,
    # y ACCION[0,3) sin ningún gold de ese tipo (falso positivo). El PLAZO de gold no tiene contraparte
    # con offsets exactos (falso negativo NO aplica aquí porque sí hay una pareja con IoU >= 0.5).
    gold = [("SUJETO", 0, 10), ("PLAZO", 20, 30)]
    pred = [("SUJETO", 0, 10), ("PLAZO", 22, 30), ("ACCION", 0, 3)]
    df = E.clasificar_errores_tarea_b("f1", gold, pred, iou_min=0.5)
    por_tipo = df.set_index("tipo").tipo_error.to_dict()
    assert por_tipo["SUJETO"] == "ACIERTO"
    assert por_tipo["PLAZO"] == "EXTRACCION_PARCIAL"               # IoU=0.8 >= 0.5, pero límites no exactos
    assert por_tipo["ACCION"] == "FALSO_POSITIVO"                  # ningún gold de tipo ACCION


def test_tarea_b_falso_negativo_cuando_no_hay_ningun_pred_con_iou_suficiente():
    gold = [("SUJETO", 0, 10)]
    pred = [("SUJETO", 50, 60)]                                     # sin solapamiento -> no se empareja
    df = E.clasificar_errores_tarea_b("f1", gold, pred, iou_min=0.5)
    assert len(df) == 2
    assert set(df.tipo_error) == {"FALSO_NEGATIVO", "FALSO_POSITIVO"}


def test_tarea_b_sujeto_incorrecto_cuando_el_atributo_difiere_pese_a_emparejar():
    gold = [("SUJETO", 0, 10, {"sujeto_tipo": "regulado"})]
    pred = [("SUJETO", 0, 10, {"sujeto_tipo": "autoridad"})]        # mismos límites, atributo distinto
    df = E.clasificar_errores_tarea_b("f1", gold, pred)
    assert df.iloc[0].tipo_error == "SUJETO_INCORRECTO"


def test_tarea_b_plazo_incorrecto_cuando_la_periodicidad_difiere():
    gold = [("PLAZO", 0, 10, {"periodicidad": "anual"})]
    pred = [("PLAZO", 0, 10, {"periodicidad": "mensual"})]
    df = E.clasificar_errores_tarea_b("f1", gold, pred)
    assert df.iloc[0].tipo_error == "PLAZO_INCORRECTO"


def test_tarea_b_rechaza_tipo_de_span_fuera_del_catalogo():
    with pytest.raises(ValueError):
        E.clasificar_errores_tarea_b("f1", [("NO_EXISTE", 0, 5)], [])


def test_atribuir_origen_marca_ocr_y_deja_none_si_no_se_conoce():
    df = E.clasificar_errores_tarea_a(["f1", "f2", "f3"], ["OBLIGACION"] * 3, ["NINGUNA", "OBLIGACION", "NINGUNA"])
    con_origen = E.atribuir_origen(df, {"f1": "ocr", "f2": "nativo"})
    m = con_origen.set_index("frag_id").origen_ocr
    assert m["f1"] is True and m["f2"] is False and m["f3"] is None    # f3 no está en origen_por_frag


def test_agrupar_por_tipo_error_cuenta_y_ordena_de_mayor_a_menor():
    frag_ids = [f"f{i}" for i in range(5)]
    y = ["OBLIGACION"] * 5
    p = ["OBLIGACION", "OBLIGACION", "OBLIGACION", "NINGUNA", "NINGUNA"]
    df = E.clasificar_errores_tarea_a(frag_ids, y, p)
    resumen = E.agrupar_por_tipo_error(df)
    assert resumen.set_index("tipo_error").conteo.to_dict() == {"ACIERTO": 3, "ERROR_CLASIFICACION": 2}
    assert resumen.iloc[0].tipo_error == "ACIERTO"                 # el más frecuente va primero


def test_agrupar_por_tipo_error_desglosa_tambien_por_origen_ocr_si_existe():
    df = E.clasificar_errores_tarea_a(["f1", "f2"], ["OBLIGACION"] * 2, ["NINGUNA", "NINGUNA"])
    con_origen = E.atribuir_origen(df, {"f1": "ocr", "f2": "nativo"})
    resumen = E.agrupar_por_tipo_error(con_origen)
    assert set(resumen.columns) == {"tipo_error", "origen_ocr", "conteo"}
    assert len(resumen) == 2                                       # un renglón por (tipo_error, origen_ocr)


def test_registro_de_error_valido_construye_con_defaults():
    r = E.nuevo_registro_error("f1", "ERROR_CLASIFICACION", causa="confusión PERMISO/POTESTAD por sujeto implícito")
    assert r["validado_humano"] is False and r["observacion"] == ""
    E.validar_registro_error(r)                                    # no debe lanzar


def test_registro_de_error_rechaza_tipo_error_desconocido():
    with pytest.raises(E.RegistroErrorInvalido):
        E.nuevo_registro_error("f1", "TIPO_INVENTADO")


def test_registro_de_error_rechaza_fecha_invalida():
    with pytest.raises(E.RegistroErrorInvalido):
        E.nuevo_registro_error("f1", "ACIERTO", fecha_registro="no-es-fecha")


def test_exportar_analisis_errores_escribe_detalle_y_resumen(tmp_path):
    df = E.clasificar_errores_tarea_a(["f1", "f2"], ["OBLIGACION", "NINGUNA"], ["NINGUNA", "NINGUNA"])
    rutas = E.exportar_analisis_errores(df, tmp_path, "prueba")
    assert set(rutas) == {"detalle", "resumen"}
    for r in rutas.values():
        assert r.exists() and r.stat().st_size > 0
