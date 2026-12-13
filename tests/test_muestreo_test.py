"""Muestreo del test gold: tope por documento, estratificación con sobremuestreo, OCR, confidencialidad, determinismo y lotes sin etiquetas."""
from __future__ import annotations

import pandas as pd
import pytest

from src.corpus.confidencial import FragmentoConfidencial, exigir_citables, ids_confidenciales, solo_citables
from src.guard import RevisionVisualPendiente, exigir_revision_visual
from src.sampling import muestreo_test as mt

CUOTAS = {"prohibicion": 0.25, "permiso": 0.25, "obligacion": 0.20, "potestad": 0.10, "constitutiva": 0.05, "ninguna": 0.15}
SOBRE = ["prohibicion", "permiso"]
ESTRAT = ["jerarquia", "emisor", "heur_modal"]


def _pool(docs=4, por_doc=100, jerarquias=("resolucion",), emisores=("ARCOTEL",)):
    """Pool sintético: por documento 70 «ninguna», 20 «obligacion», 8 «permiso», 2 «prohibicion» (la heurística encuentra pocas prohibiciones)."""
    filas = []
    for d in range(docs):
        clases = ["ninguna"] * 70 + ["obligacion"] * 20 + ["permiso"] * 8 + ["prohibicion"] * 2
        for k in range(por_doc):
            filas.append({"frag_id": f"d{d}-f{k:03d}", "doc_id": f"d{d}", "orden": k, "texto": f"texto {d}-{k}", "heur_modal": clases[k % len(clases)],
                          "jerarquia": jerarquias[d % len(jerarquias)], "emisor": emisores[d % len(emisores)], "seccion": "dispositivo",
                          "texto_origen": "nativo", "revision_visual_ok": False, "pagina": 1, "char_start": k * 10, "char_end": k * 10 + 9})
    return pd.DataFrame(filas)


def test_ningun_documento_supera_el_tope_y_la_muestra_se_queda_corta_sin_relajarlo():
    m = mt.seleccionar(_pool(docs=4), n=200, tope=10, cuotas=CUOTAS, sobremuestreo=SOBRE, estratificar_por=ESTRAT, semilla=42)
    assert len(m) == 40 and (m.groupby("doc_id").size() == 10).all()         # 4 documentos × 10: no se llega a 200 y el tope no se toca
    assert m.frag_id.is_unique


def test_alcanza_el_objetivo_cuando_hay_documentos_suficientes():
    m = mt.seleccionar(_pool(docs=25), n=200, tope=10, cuotas=CUOTAS, sobremuestreo=SOBRE, estratificar_por=ESTRAT, semilla=42)
    assert len(m) == 200 and m.groupby("doc_id").size().max() <= 10


def test_las_clases_raras_se_sobremuestrean_y_las_prohibiciones_entran_todas_si_caben():
    pool = _pool(docs=4)
    m = mt.seleccionar(pool, n=40, tope=10, cuotas=CUOTAS, sobremuestreo=SOBRE, estratificar_por=ESTRAT, semilla=42)
    nat = (pool.heur_modal == "prohibicion").mean(), (pool.heur_modal == "permiso").mean()
    en_m = (m.heur_modal == "prohibicion").mean(), (m.heur_modal == "permiso").mean()
    assert en_m[0] > 4 * nat[0] and en_m[1] > 2 * nat[1]                      # bastante por encima de su prevalencia natural
    assert (m.heur_modal == "prohibicion").sum() == 8                         # las 8 prohibiciones del pool caben bajo el tope y entran todas


def test_estratifica_por_jerarquia_y_emisor_ademas_de_la_clase():
    pool = _pool(docs=8, jerarquias=("ley", "resolucion"), emisores=("ARCOTEL", "MINTEL"))
    m = mt.seleccionar(pool, n=80, tope=10, cuotas=CUOTAS, sobremuestreo=SOBRE, estratificar_por=ESTRAT, semilla=7)
    celdas = m.groupby(["jerarquia", "emisor"]).size()
    assert len(celdas) == 2 and celdas.min() == celdas.max() == 40           # dos celdas del mismo tamaño en el pool → mitad y mitad


def test_es_determinista_con_la_semilla_y_cambia_con_otra():
    kw = dict(n=60, tope=10, cuotas=CUOTAS, sobremuestreo=SOBRE, estratificar_por=ESTRAT)
    a, b, c = (mt.seleccionar(_pool(docs=10), semilla=s, **kw) for s in (42, 42, 43))
    assert a.frag_id.tolist() == b.frag_id.tolist() and set(a.frag_id) != set(c.frag_id)
    assert mt.hash_muestra(a) == mt.hash_muestra(b.sample(frac=1, random_state=1))       # el hash no depende del orden de las filas
    assert mt.hash_muestra(a) != mt.hash_muestra(c)


def _pool_celdas_disjuntas():
    """2 celdas (jerarquia×emisor) con clases heur_modal disjuntas entre sí, 4 documentos de 20 fragmentos cada una."""
    filas = []
    for prefijo, jer, emi, clases in (("a", "jA", "eA", ("obligacion", "permiso")), ("b", "jB", "eB", ("prohibicion", "constitutiva"))):
        for d in range(4):
            for k in range(20):
                filas.append({"frag_id": f"{prefijo}{d}-f{k:03d}", "doc_id": f"{prefijo}{d}", "orden": k, "texto": f"{prefijo}{d}-{k}",
                              "heur_modal": clases[k % 2], "jerarquia": jer, "emisor": emi, "seccion": "dispositivo",
                              "texto_origen": "nativo", "revision_visual_ok": False, "pagina": 1, "char_start": k * 10, "char_end": k * 10 + 9})
    return pd.DataFrame(filas)


def test_seleccionar_una_celda_no_afecta_a_otra():
    # Hallazgo de la autora, 2026-09-22 (mismo patrón que _split_por_documento()): antes del fix, un único Generator
    # compartido consumido en el orden de groupby(["heur_modal", "celda"]) hacía que quitar un documento de una celda
    # desplazara el sorteo de las celdas siguientes en ese orden, aunque no compartieran clase ni tuvieran ninguna
    # relación con el cambio.
    pool = _pool_celdas_disjuntas()
    kw = dict(n=40, tope=10, cuotas=CUOTAS, sobremuestreo=SOBRE, estratificar_por=ESTRAT, semilla=42)
    m1 = mt.seleccionar(pool, **kw)
    celda_b_antes = sorted(m1[m1.jerarquia == "jB"].frag_id)

    sin_uno = pool[pool.doc_id != "a0"].reset_index(drop=True)            # quita UN documento entero de la celda A
    m2 = mt.seleccionar(sin_uno, **kw)
    celda_b_despues = sorted(m2[m2.jerarquia == "jB"].frag_id)

    assert celda_b_antes                                                   # sanity: la celda B sí eligió algo
    assert celda_b_antes == celda_b_despues


def test_fragmentos_ocr_sin_revision_quedan_retenidos_y_con_revision_entran(tmp_path):
    pool = _pool(docs=2, por_doc=20)
    pool.loc[pool.frag_id.isin(["d0-f000", "d0-f001", "d1-f000"]), "texto_origen"] = "ocr"
    pool = mt.aplicar_revision_visual(pool, tmp_path / "no_existe.csv")
    elegibles, retenidos = mt.separar_ocr_pendiente(pool)
    assert set(retenidos.frag_id) == {"d0-f000", "d0-f001", "d1-f000"} and len(elegibles) == 37
    csv = tmp_path / "rev.csv"
    pd.DataFrame({"frag_id": ["d0-f000", "d0-f001", "d1-f000"], "revision_visual_ok": ["SI", "", "sí"]}).to_csv(csv, index=False)
    pool2 = mt.aplicar_revision_visual(_pool(docs=2, por_doc=20).assign(texto_origen=lambda d: d.frag_id.map(lambda x: "ocr" if x in ("d0-f000", "d0-f001", "d1-f000") else "nativo")), csv)
    _, ret2 = mt.separar_ocr_pendiente(pool2)
    assert set(ret2.frag_id) == {"d0-f001"}                                    # solo el que la autora no marcó SI
    with pytest.raises(RevisionVisualPendiente):
        exigir_revision_visual(pool[pool.frag_id == "d0-f000"])                # la salvaguarda del guard sigue vigente


def test_los_documentos_confidenciales_no_se_pueden_citar():
    docs = pd.DataFrame({"doc_id": ["a", "b", "c"], "confidencial": [True, False, None]})
    conf = ids_confidenciales(docs)
    assert conf == {"a"}
    df = pd.DataFrame({"doc_id": ["a", "b"], "texto": ["x", "y"]})
    assert solo_citables(df, conf).doc_id.tolist() == ["b"]
    with pytest.raises(FragmentoConfidencial):
        exigir_citables(df, conf, donde="muestra")
    exigir_citables(solo_citables(df, conf), conf)                             # ya filtrado: pasa


def test_los_lotes_de_anotadores_no_llevan_etiquetas_ni_estratos_y_difieren_en_el_orden(tmp_path):
    pool = _pool(docs=3, por_doc=30)
    m = mt.seleccionar(pool, n=30, tope=10, cuotas=CUOTAS, sobremuestreo=SOBRE, estratificar_por=ESTRAT, semilla=42)
    mt.exportar_lotes(m, pd.Series({"d0": "a.pdf", "d1": "b.pdf", "d2": "c.pdf"}), tmp_path, 42)
    a, b = (pd.read_csv(tmp_path / f"lote_anotador_{x}.csv", dtype=str, keep_default_na=False) for x in "AB")
    for lote in (a, b):
        assert not any(c.startswith("heur") or c in ("estrato", "razon", "orden_seleccion", "heur_modal") for c in lote.columns)
        assert (lote.clase_tarea_A == "").all() and set(lote.archivo) <= {"a.pdf", "b.pdf", "c.pdf"}
    assert set(a.frag_id) == set(b.frag_id) and a.frag_id.tolist() != b.frag_id.tolist()


def test_que_daria_cada_tope():
    elegibles = _pool(docs=4, por_doc=100)
    t = mt.analizar_topes(elegibles, 200, [10, 25, 50, None])
    assert t.tamaño_alcanzable.tolist() == [40, 100, 200, 200]
    assert t.documentos_minimos_para_el_objetivo.tolist() == [20, 8, 4, 1]


def test_con_poca_capacidad_las_cuotas_se_reparten_sobre_lo_que_cabe_y_no_se_pierden_clases():
    pool = _pool(docs=4, por_doc=100)
    pool.loc[pd.Series(pool.index % 100, index=pool.index).between(85, 89), "heur_modal"] = "potestad"           # 5 potestades por documento; con n = 200 y capacidad 40 no deben quedar fuera
    m = mt.seleccionar(pool, n=200, tope=10, cuotas=CUOTAS, sobremuestreo=SOBRE, estratificar_por=ESTRAT, semilla=42)
    assert len(m) == 40 and {"prohibicion", "permiso", "obligacion", "potestad", "ninguna"} <= set(m.heur_modal)
    assert mt.capacidad(pool, 10) == 40 and mt.capacidad(pool, 1000) == 400


def test_el_analisis_de_topes_no_da_pesos_mayores_al_100_por_ciento():
    t = mt.analizar_topes(_pool(docs=4, por_doc=100), 200, [10, None])
    assert t.peso_maximo_de_un_documento.tolist() == ["25%", "50%"]      # con 4 documentos iguales y sin tope, uno solo podría aportar hasta la mitad de 200


def test_maximo_con_el_5_por_ciento_del_gold_final_exige_al_menos_20_documentos():
    veinte = pd.Series([12] * 20)                                   # 20 documentos con 12 fragmentos: 200 con tope 10
    assert mt.maximo_con_porcentaje(veinte) == (200, 10)
    diecinueve = pd.Series([50] * 19)                               # con 19 documentos, ningún N puede repartirse sin pasar del 5 %
    assert mt.maximo_con_porcentaje(diecinueve) == (0, 0)
    treinta_pocos = pd.Series([6] * 30)                             # 30 documentos con 6 fragmentos: N=180 → tope 9, pero solo caben 6 por documento = 180 ✓
    assert mt.maximo_con_porcentaje(treinta_pocos) == (180, 9)
    assert mt.maximo_con_porcentaje(pd.Series([6] * 25)) == (0, 0) or mt.maximo_con_porcentaje(pd.Series([6] * 25))[0] <= 150   # 25 docs de 6: como mucho 150 (tope 7 > 6)


def test_la_regla_de_la_autora_etiqueta_cada_escenario():
    assert mt.estado_regla(200) == "alcanza 200"
    assert mt.estado_regla(163) == "objetivo baja a 163 (limitación)"
    assert mt.estado_regla(150) == "objetivo baja a 150 (limitación)"
    assert mt.estado_regla(149).startswith("< 150")


def test_clasificar_por_documentos_tres_niveles():
    """Decisión de la autora, 2026-09-21 (5.ª tanda): tope SIEMPRE fijo + diversidad mínima de 15 documentos."""
    pleno = mt.clasificar_por_documentos(20)
    assert pleno["viable"] and not pleno["declarar_limitacion"] and pleno["clasificacion"] == ">= 20 documentos"
    assert mt.clasificar_por_documentos(23)["clasificacion"] == ">= 20 documentos"
    limitado = mt.clasificar_por_documentos(17)
    assert limitado["viable"] and limitado["declarar_limitacion"] and limitado["clasificacion"] == "15-19 documentos"
    limitado_piso = mt.clasificar_por_documentos(15)
    assert limitado_piso["viable"] and limitado_piso["declarar_limitacion"]
    no_viable = mt.clasificar_por_documentos(13)
    assert not no_viable["viable"] and no_viable["declarar_limitacion"] and no_viable["clasificacion"] == "< 15 documentos"
    assert not mt.clasificar_por_documentos(0)["viable"]


def test_la_tabla_de_escenarios_da_tamano_por_documentos_y_casos_por_clase(monkeypatch):
    import src.run_fase1 as rf
    cuotas = {"prohibicion": 0.25, "permiso": 0.25, "obligacion": 0.20, "potestad": 0.10, "constitutiva": 0.05, "ninguna": 0.15}
    cfg = {"muestreo": {"regla_gold": {"objetivo": 200, "piso": 150, "tope_pct": 0.05, "minimo_por_clase_para_ic": 20,
                                       "minimo_documentos_gold": 15, "documentos_para_objetivo_pleno": 20},
                        "tope_por_documento": 10, "cuotas_heur_modal": cuotas,
                        "sobremuestreo": SOBRE, "estratificar_por": ESTRAT}, "splits": {"T1": "2024-12-31", "T2": "2026-01-01"}, "semilla": 42,
           "regla_T2": {"escenarios_si_no_alcanza": [{"T1": "2024-06-30", "T2": "2025-07-01"}], "escenarios_anteriores_informativos": []}, "_raiz": pytest.importorskip("pathlib").Path("no_existe")}
    pools = {"2026-01-01": _pool(docs=4, por_doc=100), "2025-07-01": _pool(docs=24, por_doc=100)}
    monkeypatch.setattr(rf, "contar_test_periodo", lambda cand, docs, T2, *a, **k: ({}, pools[str(T2)]))
    docs = pd.DataFrame({"excluido_motivo": [None], "es_tabular": [False], "es_anexo": [False], "destino_forzado": [None], "acto_normativo": [True], "norma_interna": [False],
                         "lo_a": [pd.Timestamp("2024-06-01")], "hi_a": [pd.Timestamp("2024-06-01")]})
    tam, cls = rf.escenarios_gold(pd.DataFrame(), docs, cfg)
    assert tam["escenario"].tolist() == ["Hipótesis", "Escenario 1"]
    hip, e1 = tam.iloc[0], tam.iloc[1]
    assert hip["gold con tope fijo de 10"] == 40 and hip["regla (tope fijo)"].startswith("< 150")
    assert hip["clasificación (diversidad de documentos)"] == "< 15 documentos" and hip["viable para el gold principal"] == "no"
    assert e1["gold con tope fijo de 10"] == 200 and e1["regla (tope fijo)"] == "alcanza 200"
    assert e1["clasificación (diversidad de documentos)"] == ">= 20 documentos" and e1["viable para el gold principal"] == "sí"
    fila = cls[cls.escenario == "Hipótesis"].iloc[0]
    assert fila["N"] == 40 and fila["prohibicion"].endswith("/ 8*") and "prohibicion" in fila["clases con < 20 casos en el gold"]
    assert "prohibicion" in fila["clases que no pueden llegar a 20"]                     # 8 posibles bajo el tope: nunca llega a 20 aunque se cambien las cuotas
    assert "ninguna" not in fila["clases que no pueden llegar a 20"] and fila["ninguna"].endswith("/ 40*")     # la mayoritaria sí podría llegar a 20 (máx. 40), aunque en la muestra quede en 8
