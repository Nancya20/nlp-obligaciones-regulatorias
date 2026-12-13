import pandas as pd
import pytest

from src.corpus.acto import clasificar_alcance, es_acto_normativo, forma_acto
from src.guard import RevisionVisualPendiente, exigir_revision_visual


def _a(t):
    return clasificar_alcance(t)["alcance_acto"]


def test_recursos_y_habilitaciones_son_individuales():
    assert _a("RESUELVE:\nArtículo 1.- AVOCAR conocimiento del Recurso de Apelación signado con trámite No. X") == "individual"
    assert _a("RESUELVE:\nArtículo 3.- DECLARAR LA NULIDAD de la Resolución No. ARCOTEL-CZO2-RPAS-2026-004") == "individual"
    assert _a("RESUELVE:\nArt. 1.- Otorgar el título habilitante a la compañía SETEL S.A.") == "individual"


def test_expedir_una_norma_es_general_y_aprobar_depende_del_objeto():
    assert _a("RESUELVE:\nArt. 1.- Expedir la siguiente Norma Técnica para el despliegue de redes aéreas.") == "general"
    assert _a("RESUELVE:\nArtículo 1.- Aprobar el Plan Nacional de Frecuencias del Ecuador 2026.") == "general"
    assert _a("RESUELVE:\nArtículo 1.- Aprobar la proforma presupuestaria de la Agencia para el ejercicio 2026.") == "administrativo"
    assert _a("RESUELVE:\nArtículo 1.- Reformar el Plan Operativo Anual POA 2026 de la Agencia.") == "administrativo"
    assert _a("RESUELVE:\nArtículo 1.- Reformar el Reglamento para otorgar títulos habilitantes.") == "general"


def test_disponer_a_los_prestadores_es_general_y_disponer_el_archivo_es_individual():
    assert _a("RESUELVE:\nArt. 1.- Disponer a los prestadores de servicios que reporten sus indicadores cada mes.") == "general"
    assert _a("RESUELVE:\nArtículo 2.- Disponer el archivo del recurso de apelación interpuesto por el señor X.") == "individual"


def test_usa_la_ultima_marca_dispositiva_y_sin_texto_es_indeterminado():
    t = "Que, el artículo 5 dice: RESUELVE: Art. 1.- Expedir algo.\nCONSIDERANDO\nRESUELVE:\nArt. 1.- NEGAR el recurso."
    assert clasificar_alcance(t)["verbo_operativo"] == "NEGAR"
    assert _a("texto sin parte dispositiva") == "indeterminado"


def test_expedir_sin_articulo_y_forma_nominal_son_generales():
    # 0086: tras RESUELVE viene "Expedir el acto normativo…" y solo después el "Artículo 1.- Objeto.- … ESTA Norma…"
    t = "RESUELVE\nExpedir el acto normativo denominado:\nNORMA TÉCNICA PARA EL DESPLIEGUE DE REDES\nCAPÍTULO I\nArtículo 1.- Objeto.- ESTA Norma aplica a todas las personas"
    r = clasificar_alcance(t)
    assert r["alcance_acto"] == "general" and r["verbo_operativo"] == "EXPEDIR" and not r["norma_interna"]
    # 0027: "RESUELVE: La actualización de la regulación…"
    assert _a("RESUELVE:\nLa actualización de la regulación que viabiliza las exoneraciones a favor de personas adultas mayores.\nArtículo 1.- Objeto.-") == "general"
    # sin verbo reconocido, pero el primer artículo es de objeto/ámbito: estructura de regla general
    r = clasificar_alcance("RESUELVE:\nArtículo 1.- Objeto.- La presente regulación establece las condiciones de acceso.")
    assert r["alcance_acto"] == "general" and r["regla_alcance"].startswith("estructura")


def test_articulo_en_letras_coma_y_separadores_raros():
    assert _a("RESUELVE:\nARTÍCULO UNO.- AVOCAR CONOCIMIENTO Y ACOGER el INFORME PARA SUSPENSIÓN DE LOS TÉRMINOS DEL CRONOGRAMA") == "individual"
    assert _a("RESUELVE:\nArtículo Uno. - Aprobar el Plan Anual de Contratación de la Agencia para 2026.") == "administrativo"
    assert _a("RESUELVE:\nArt. 1.- AUTORIZAR, el inicio del procedimiento de Contratación en el Extranjero, para la suscripción.") == "administrativo"
    assert _a("RESUELVE:\n“ARTÍCULO DOS. - Incluir en el Anexo B, Apéndice B1, las condiciones específicas del registro.") == "general"


def test_el_objeto_manda_no_el_verbo_ni_las_palabras_de_la_agencia_o_del_fundamento():
    # "procedimiento de Catálogo Electrónico" no es una norma general; "Agencia de Regulación…" tampoco contiene el objeto
    assert _a("RESUELVE:\nArtículo uno.- Aprobar la contratación a través del procedimiento de Catálogo Electrónico del proceso X") == "administrativo"
    assert _a("RESUELVE:\nArtículo Uno.- Autorizar de manera excepcional a los servidores públicos de la Agencia de Regulación y Control "
              "de las Telecomunicaciones, que posean licencia, para que conduzcan los vehículos.") == "administrativo"
    # el Informe que solo fundamenta la decisión (tras la coma / «según») no la vuelve administrativa
    assert _a("RESUELVE:\nArtículo 1. Aprobar la Actualización Integral del Plan Nacional de Frecuencias (PNF), según el Anexo 1 de la presente "
              "Resolución, con base en el Informe Técnico IT-2026-01.") == "general"
    assert _a("RESUELVE:\nArtículo 1.- Dar por conocido y aprobado el Presupuesto del año 2026 de la Agencia.") == "administrativo"
    assert _a("RESUELVE:\nArtículo 1.- Conocer y aprobar el Plan Estratégico Institucional 2025-2029.") == "administrativo"


def test_norma_interna_se_marca_pero_sigue_siendo_general():
    r = clasificar_alcance("RESUELVE:\nExpedir el «REGLAMENTO INTERNO PARA EL FUNCIONAMIENTO DEL COMITÉ DE SEGURIDAD DE LA INFORMACIÓN»")
    assert r["alcance_acto"] == "general" and r["norma_interna"]


def test_delegaciones_de_competencias_son_administrativas_y_el_codigo_de_etica_es_interno():
    # ARCOTEL-2025-0026 y 2025-0276 salían como «general» (EXPEDIR / REFORMAR): son organización interna de la agencia
    assert _a("RESUELVE:\nExpedir las siguientes: DELEGACIONES DE COMPETENCIAS, FACULTADES Y ATRIBUCIONES PARA LA GESTIÓN DE LOS PROCESOS") == "administrativo"
    assert _a("RESUELVE:\nARTÍCULO 1: Reformar y sustituir en el artículo 1 de la Resolución Nro. ARCOTEL-2022-0334 de 20 de octubre de 2022, "
              "las delegaciones dadas al o la responsable de la Coordinación General Administrativa Financiera") == "administrativo"
    r = clasificar_alcance("RESUELVE:\nEXPEDIR EL CÓDIGO DE ÉTICA DE LOS SERVIDORES DE LA AGENCIA DE REGULACIÓN Y CONTROL DE LAS TELECOMUNICACIONES, ARCOTEL.")
    assert r["alcance_acto"] == "general" and r["norma_interna"]
    # una norma técnica para prestadores NO es interna
    assert not clasificar_alcance("RESUELVE:\nExpedir la NORMA TÉCNICA PARA LA OPERACIÓN DE REDES COMUNITARIAS DE TELECOMUNICACIONES")["norma_interna"]


def test_override_documentado_cambia_el_campo_y_deja_nota():
    from src.run_fase1 import aplicar_overrides
    d = pd.DataFrame({"nombre": ["a.pdf", "CIBERSEGURIDAD 2026.pdf"], "tipo_documento": ["norma", "norma"]})
    o = aplicar_overrides(d, [{"archivo": "CIBERSEGURIDAD 2026.pdf", "campos": {"tipo_documento": "informe_o_presentacion"}, "motivo": "resumen interno"}])
    assert o.tipo_documento.tolist() == ["norma", "informe_o_presentacion"]
    assert o.override_nota.tolist() == [None, "resumen interno"]
    assert d.tipo_documento.tolist() == ["norma", "norma"]              # no muta el original


def _docs_base(nombres, overrides=None, **extra):
    from src.run_fase1 import preparar_docs
    base = dict(dominio="telecom", doc_id="x", procesado=True, origen="scraping_arcotel", tipo_documento="norma", jerarquia="resolucion",
                menciona_norma_tecnica=False, alcance_acto="general", fecha_efectiva="2026-03-01", fecha_ro="2026-03-01",
                fecha_ro_confianza="alta", man_numero="ARCOTEL-2026-0001", subtipo_scraping=None, autoridad_emisora="direccion_ejecutiva",
                man_clase="resolucion_arcotel", emisor="ARCOTEL", n_candidatos=100)
    filas = [dict(base, doc_id=f"d{i}", nombre=n, **{k: (v[i] if isinstance(v, list) else v) for k, v in extra.items()}) for i, n in enumerate(nombres)]
    return preparar_docs(pd.DataFrame(filas), "2024-12-31", "2026-01-01", overrides=overrides)


def test_extracto_y_anexo_no_son_candidatos_aunque_el_acto_sea_normativo():
    o = _docs_base(["resolucion_arcotel-2026-0001.pdf", "extracto_de_resolucion_no._arcotel-2026-0002.pdf", "anexo_1_res_03-02so.pdf",
                    "resolucion_arcotel-2026-0003.pdf"], alcance_acto=["general", "general", "general", "individual"])
    assert o.acto_normativo.tolist() == [True, False, False, False]
    assert o.acto_normativo_acto.tolist() == [True, True, True, False]      # el acto de un extracto sí es normativo
    assert (o.forma_acto == "resolucion").all()
    # motivos de exclusión: el extracto y el acto individual no entran al corpus; el anexo no se excluye (va a aux_train por tabular/anexo)
    assert o.excluido_motivo.isna().tolist() == [True, False, True, False]
    assert "extracto" in o.excluido_motivo[1] and "individual" in o.excluido_motivo[3]


def test_dominio_parte_de_la_carpeta_y_solo_cambia_con_evidencia():
    o = _docs_base(["a.pdf", "b.pdf", "c.pdf", "d.pdf", "e.pdf", "COIP.pdf"], emisor=["ARCOTEL", "SCE", "ASAMBLEA NACIONAL", "ASAMBLEA NACIONAL", "ASAMBLEA NACIONAL", "CORTE NACIONAL DE JUSTICIA"],
                   tema_telecom=[False, False, True, False, False, False], tema_competencia=[False] * 6, n_candidatos=[100, 100, 100, 100, 0, 100])
    # a: ARCOTEL → telecom; b: SCE → competencia; c: la LOT (Asamblea, tema telecom) se queda; d: ley general con texto y sin tema del sector → general;
    # e: SIN texto (escaneo pendiente de OCR): no hay evidencia, conserva su carpeta; COIP (Corte Nacional): general
    assert o.dominio.tolist() == ["telecom", "competencia", "telecom", "general", "telecom", "general"]
    assert (o.dominio_origen == "telecom").all()


def test_dominio_de_general_a_telecom_solo_si_el_nombre_lo_dice():
    o = _docs_base(["TELECOMUNICACIOENS - LEY_ORGANICA_DE_TELECOMUNICACIONES.pdf", "ADULTOS MAYORES - LEY ORGANICA.pdf"], dominio="general",
                   emisor=["ASAMBLEA NACIONAL", "ARCOTEL"])
    assert o.dominio.tolist() == ["telecom", "general"]         # la ley de adultos mayores cita a ARCOTEL pero no es del sector


def test_dominio_reconoce_palabras_clave_con_guion_bajo_o_medio():
    # Hallazgo de la autora, 2026-09-22: "Acuerdo_004-CG-2023__Normas_de_Control_Interno.pdf" se quedaba en "telecom" (por carpeta) porque
    # el guion bajo entre "CONTROL" y "INTERNO" impedía que matcheara "CONTROL INTERNO" de _NOMBRE_GENERAL — contaminaba val/test.
    o = _docs_base(["Acuerdo_004-CG-2023__Normas_de_Control_Interno.pdf", "SRI-Impuesto_a_la_Renta-2023.pdf"],
                   emisor=["otro", "otro"], tema_telecom=[False, False], tema_competencia=[False, False], n_candidatos=[100, 100])
    assert o.dominio.tolist() == ["general", "general"]


def test_dominio_forzado_se_aplica_despues_de_asignar_dominio_y_sobrevive_la_reclasificacion():
    # Hallazgo de la autora, 2026-09-22: un override `dominio:` directo (via aplicar_overrides) no sobrevive porque aplicar_overrides()
    # corre ANTES que asignar_dominio() en preparar_docs(), que lo recalcula por carpeta/nombre/emisor. dominio_forzado se aplica DESPUÉS
    # de asignar_dominio(), igual que destino_forzado/excluido_forzado.
    o = _docs_base(["Codificacion Resolucion 72 -enero 2019.pdf"], emisor=["otro"], tema_telecom=[False], tema_competencia=[False])
    assert o.dominio.tolist() == ["telecom"]          # sin override: ni el nombre ni el emisor dan evidencia, se queda en telecom
    o2 = _docs_base(["Codificacion Resolucion 72 -enero 2019.pdf"], emisor=["otro"], tema_telecom=[False], tema_competencia=[False],
                     overrides=[{"archivo": "Codificacion Resolucion 72 -enero 2019.pdf", "campos": {"dominio_forzado": "general"},
                                 "motivo": "SERCOP (Resolución 72 codificada); sin evidencia en el nombre"}])
    assert o2.dominio.tolist() == ["general"]
    assert o2.override_nota.tolist() == ["SERCOP (Resolución 72 codificada); sin evidencia en el nombre"]


def test_norma_interna_solo_de_arcotel_o_mintel():
    o = _docs_base(["a.pdf", "b.pdf"], emisor=["ARCOTEL", "otro"], norma_interna=[True, True])
    assert o.norma_interna.tolist() == [True, False]             # el «Régimen Tributario Interno» no es una norma interna de la agencia


def test_emisor_se_enumera_y_se_conserva_el_detalle():
    o = _docs_base(["a.pdf", "b.pdf", "c.pdf"], emisor=["CONATEL", "SUPERCIAS", "GAD / MUNICIPIO"])
    assert o.emisor.tolist() == ["otro", "SUPERCIAS", "otro"] and o.emisor_detalle.tolist() == ["CONATEL", "SUPERCIAS", "GAD / MUNICIPIO"]


def test_ventana_de_la_lot_y_no_normativos_se_excluyen_con_motivo():
    o = _docs_base(["lot.pdf", "vieja.pdf", "informe.pdf", "sentencia.pdf", "anio2014.pdf"], fecha_efectiva=["2015-02-18", "2014-12-31", "2020-01-01", "2020-01-01", None],
                   fecha_ro=[None] * 5, fecha_ro_confianza=[None] * 5, tipo_documento=["norma", "norma", "informe_o_presentacion", "sentencia", "norma"],
                   anio_efectivo=[None, None, None, None, 2014])
    m = o.excluido_motivo.tolist()
    assert pd.isna(m[0]) and isinstance(m[2], str) and isinstance(m[3], str)
    assert m[1].startswith("regimen_anterior_a_la_LOT") and m[4].startswith("regimen_anterior_a_la_LOT")      # completa y solo-año
    assert "informe" in m[2] and "sentencia" in m[3]


def test_la_ventana_de_la_lot_no_excluye_competencia_solo_telecom():
    # Hallazgo de la autora, 2026-09-22: la LORCPM (2011, dominio=competencia) NO fue derogada por la LOT — el criterio "régimen
    # anterior a la LOT" es específico de telecom; antes excluía también competencia y sacaba la LORCPM del corpus por error.
    o = _docs_base(["lorcpm.pdf", "vieja_telecom.pdf"], dominio=["competencia", "telecom"],
                   fecha_efectiva=["2011-10-13", "2011-10-13"], fecha_ro=[None, None], fecha_ro_confianza=[None, None])
    m = o.excluido_motivo.tolist()
    assert pd.isna(m[0])                                    # competencia: no se excluye por la ventana
    assert m[1].startswith("regimen_anterior_a_la_LOT")      # telecom: sigue excluyéndose


def test_orden_de_las_reglas_del_split_y_pool_del_gold():
    from src.run_fase1 import asignar_splits, marcar_tabulares
    o = _docs_base(["norma.pdf", "interna.pdf", "tabla.pdf", "pnf.pdf", "individual.pdf"], alcance_acto=["general"] * 4 + ["individual"],
                   norma_interna=[False, True, False, False, False], destino_forzado=[None, None, None, "aux_train", None])
    fr = pd.DataFrame({"doc_id": ["d2"] * 40, "candidato": [True] * 40, "texto": ["1 200 1 300 3 400 5 500 0,5 12 15 20 1 2 3 4"] * 40})
    cfg = {"tabular": {"razon_digitos_min": 0.12, "numeros_por_palabra_min": 0.35, "fraccion_fragmentos_min": 0.5, "min_fragmentos": 30},
           "semilla": 42, "dominios": {"competencia": {"split_por_funcion": {"gold_competencia": {"fraccion_docs": 0.25, "min_docs": 2, "min_docs_estrato": 3}}},
                                       "general": {"split_por_funcion": {"gold_ood": {"fraccion_docs": 0.1, "min_docs_por_jerarquia": 1, "min_docs_estrato": 3,
                                                                                        "max_frac_compartida_con_telecom": 0.2}}}}}
    o = marcar_tabulares(o, fr, cfg)
    assert o.es_tabular.tolist() == [False, False, True, False, False]
    assert o.pool_gold.tolist() == [True, False, False, False, False]              # la interna, la tabular, la forzada y la individual quedan fuera
    cand = pd.DataFrame({"dominio": [], "grupo": [], "doc_id": []})
    s = asignar_splits(o, cand, cfg)
    assert s.split.tolist() == ["test", "aux_train", "aux_train", "aux_train", "excluido"]     # la interna va a aux_train (decisión 2026-09-21): no cuenta para el umbral ni entra al gold
    assert "norma interna" in str(s.loc[1, "split_nota"])


def _docs_general_estratos(n_por_jerarquia=5):
    filas = []
    for jer in ("ley_organica", "reglamento"):
        for i in range(n_por_jerarquia):
            filas.append(dict(doc_id=f"{jer[:3]}{i}", dominio="general", jerarquia=jer, n_candidatos=10, es_tabular=False, es_anexo=False,
                              destino_forzado=None, excluido_motivo=None, acto_normativo=True, norma_interna=False))
    return pd.DataFrame(filas)


_CFG_GOLD_OOD = {"semilla": 42, "dominios": {"general": {"split_por_funcion": {"gold_ood": {
    "fraccion_docs": 0.4, "min_docs_por_jerarquia": 1, "min_docs_estrato": 3, "max_frac_compartida_con_telecom": 1.0}}}}}
_CAND_VACIO = pd.DataFrame({"dominio": [], "grupo": [], "doc_id": []})


def test_split_por_documento_un_estrato_no_afecta_a_otro():
    # Hallazgo de la autora, 2026-09-22: antes del fix, un único RandomState compartido consumido en orden alfabético de
    # jerarquía hacía que quitar un documento de "ley_organica" desplazara el sorteo de "reglamento" (el estrato siguiente
    # en orden alfabético), aunque sus documentos no tuvieran ninguna relación con el cambio.
    from src.run_fase1 import _split_por_documento
    base = _docs_general_estratos()
    s1 = _split_por_documento(base, _CAND_VACIO, _CFG_GOLD_OOD, "general", "gold_ood", "aux_train")
    reglamento_antes = sorted(s1[(s1.jerarquia == "reglamento") & (s1.split == "gold_ood")].doc_id)

    sin_uno = base[base.doc_id != "ley0"].reset_index(drop=True)             # quita UN documento del estrato ley_organica
    s2 = _split_por_documento(sin_uno, _CAND_VACIO, _CFG_GOLD_OOD, "general", "gold_ood", "aux_train")
    reglamento_despues = sorted(s2[(s2.jerarquia == "reglamento") & (s2.split == "gold_ood")].doc_id)

    assert reglamento_antes                                                   # el estrato sí eligió algo (sanity)
    assert reglamento_antes == reglamento_despues


def test_split_por_documento_no_depende_del_orden_de_llegada():
    from src.run_fase1 import _split_por_documento
    base = _docs_general_estratos()
    mezclado = base.sample(frac=1, random_state=7).reset_index(drop=True)
    s1 = _split_por_documento(base, _CAND_VACIO, _CFG_GOLD_OOD, "general", "gold_ood", "aux_train")
    s2 = _split_por_documento(mezclado, _CAND_VACIO, _CFG_GOLD_OOD, "general", "gold_ood", "aux_train")
    assert sorted(s1[s1.split == "gold_ood"].doc_id) == sorted(s2[s2.split == "gold_ood"].doc_id)


def test_definicion_de_acto_normativo():
    assert es_acto_normativo("ley", "norma", "indeterminado")                      # las leyes son generales por naturaleza
    assert es_acto_normativo("resolucion", "norma", "general")
    assert not es_acto_normativo("resolucion", "norma", "individual")             # resolución de un recurso
    assert not es_acto_normativo("resolucion", "norma", "indeterminado")
    assert not es_acto_normativo("otro_instrumento", "norma", "general")
    assert not es_acto_normativo("resolucion", "proyecto_normativo", "general")   # un borrador no es acto
    assert forma_acto("resolucion", True) == "norma_tecnica" and forma_acto("ley_organica", False) == "ley"


def test_fragmentos_ocr_no_entran_al_gold_sin_revision_visual():
    df = pd.DataFrame([{"frag_id": "a", "texto_origen": "nativo", "revision_visual_ok": False},
                       {"frag_id": "b", "texto_origen": "ocr", "revision_visual_ok": False}])
    with pytest.raises(RevisionVisualPendiente) as e:
        exigir_revision_visual(df)
    assert "b" in str(e.value)
    df.loc[1, "revision_visual_ok"] = True
    exigir_revision_visual(df)                        # ya revisado por la autora: pasa


def test_un_articulo_de_tramite_al_inicio_no_decide_si_un_articulo_posterior_expide_una_norma():
    from src.corpus.acto import clasificar_alcance
    reforma = ("CONSIDERANDO: Que el informe técnico recomienda la reforma.\nRESUELVE:\nArtículo 1.- Avocar conocimiento y acoger el informe técnico y jurídico remitido por la Dirección Ejecutiva.\n"
               "Artículo 2.- Expedir la reforma al Reglamento para otorgar títulos habilitantes para servicios del régimen general de telecomunicaciones.\nArtículo 3.- Disponer su publicación.")
    r = clasificar_alcance(reforma)
    assert r["alcance_acto"] == "general" and r["regla_alcance"].startswith("verbo_posterior") and r["verbo_operativo"] == "EXPEDIR"


def test_un_recurso_que_empieza_con_avocar_sigue_siendo_individual():
    from src.corpus.acto import clasificar_alcance
    recurso = ("RESUELVE:\nArtículo 1.- Avocar conocimiento del recurso de apelación presentado por la compañía X.\nArtículo 2.- Aceptar el recurso.\n"
               "Artículo 3.- Disponer a la Dirección Técnica que notifique a la compañía X.")
    r = clasificar_alcance(recurso)
    assert r["alcance_acto"] == "individual" and r["verbo_operativo"] == "AVOCAR"
    presupuesto = "RESUELVE:\nArtículo 1.- Conocer el informe de ejecución presupuestaria.\nArtículo 2.- Aprobar el Plan Operativo Anual 2026."
    assert clasificar_alcance(presupuesto)["alcance_acto"] == "administrativo"          # aprobar un POA no vuelve general al acto


def test_un_acuerdo_ministerial_individual_no_es_acto_normativo_y_uno_general_si():
    assert es_acto_normativo("acuerdo_ministerial", "norma", "general")
    assert not es_acto_normativo("acuerdo_ministerial", "norma", "individual")            # delegaciones, designaciones, calificar un proyecto
    assert not es_acto_normativo("acuerdo_ministerial", "norma", "indeterminado")
    assert es_acto_normativo("reglamento", "norma", "indeterminado") and es_acto_normativo("ley", "norma", "indeterminado")      # ley y reglamento siguen siendo generales por naturaleza


def test_un_acuerdo_individual_sale_del_corpus_con_motivo():
    from src.run_fase1 import motivo_exclusion
    d = pd.DataFrame({"doc_id": ["a", "b", "c"], "dominio": ["telecom"] * 3, "forma_acto": ["acuerdo_ministerial"] * 3, "alcance_acto": ["individual", "general", "administrativo"],
                      "tipo_documento": ["norma"] * 3, "nivel_fecha": ["completa"] * 3, "lo_c": [pd.Timestamp("2026-03-01")] * 3, "hi_a": [pd.Timestamp("2026-03-01")] * 3})
    m = motivo_exclusion(d, "2015-02-18")
    assert m.iloc[0].startswith("acto individual") and pd.isna(m.iloc[1]) and m.iloc[2].startswith("acto administrativo")
