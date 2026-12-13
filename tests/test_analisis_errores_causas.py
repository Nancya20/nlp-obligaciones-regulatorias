"""Análisis de la lectura de errores (cifras agregadas, sin texto) por el propósito analisis_post_eval (2026-11-22). Todo SINTÉTICO."""
import csv
import json
from pathlib import Path

import pytest

from src import guard
from src.evaluacion import analisis_errores_causas as ac
from src.evaluacion import errores_lectura as el
from src.evaluacion import evaluacion_final as ef

SI_M = {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": "operador"}]}
NO = {"es_obligacion": "no", "pares": []}


def _fila(i, brazo, tipo, comp, muestra="sí", causa="", g="", texto="TEXTO SECRETO", nota="NOTA PRIVADA"):
    d = {c: "" for c in el.CAMPOS}
    d.update({"frag_id": i, "doc_id": "d0", "norma": "Resolución X", "brazo": brazo, "tipo_error": tipo, "compartido": comp, "muestra": muestra, "texto": texto, "causa": causa, "gold_discutible": g, "nota": nota,
              "gold_es_obligacion": "si", "pred_es_obligacion": "no"})
    return d


def _escribir(ruta, filas, codificacion="utf-8-sig", delim=","):
    with open(ruta, "w", encoding=codificacion, newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=el.CAMPOS, delimiter=delim, lineterminator="\r\n")
        w.writeheader()
        w.writerows(filas)


def _filas():
    """Lectura completa: la «G» de la primera lectura vale «sí»; F-claude tiene una fila fuera de la muestra (no leída, sin codificar)."""
    return [_fila("x:0", "R-gpt", "FN", "sí", causa="FN1", g="G"), _fila("x:0", "F-claude", "FN", "sí", causa="FN1", g="sí"),
            _fila("x:1", "R-gpt", "FP", "sí", causa="FP2", g="no"), _fila("x:1", "F-claude", "FP", "sí", causa="FP2", g="no"),
            _fila("x:2", "R-gpt", "FN", "no", causa="FN1", g="dudoso"), _fila("x:3", "F-claude", "CT", "no", muestra="no"),
            _fila("x:0", "E-robertalex", "FN", "no aplica", causa="FN1", g="sí"), _fila("x:4", "E-robertalex", "CT", "no aplica", causa="CT2", g="no"), _fila("x:5", "E-robertalex", "FN", "no aplica", causa="FN1", g="dudoso")]


def test_el_valor_de_gold_discutible_se_normaliza_y_la_g_es_si():
    assert [ac.valor_gd(x) for x in ("G", "g", "sí", "SI", "no", "dudoso", "", "  ", "quizá")] == ["sí", "sí", "sí", "sí", "no", "dudoso", "", "", "?"]


def test_las_filas_fuera_de_la_muestra_son_no_leidas_y_no_sin_causa():
    est = ac.lectura_incompleta(_filas())
    assert est["completa"] is True and est["leidas"] == 8 and est["no_leidas"] == 1 and est["leidas_sin_causa"] == 0 and est["leidas_sin_gold_discutible"] == 0
    r = ac.analizar(_filas(), ["R-gpt", "F-claude"], "E-robertalex")["por_brazo"]["F-claude"]
    assert (r["errores"], r["leidas"], r["no_leidas"], r["con_causa"], r["sin_causa"]) == (3, 2, 1, 2, 0)                   # la no leída no cuenta como «sin causa»


def test_la_lectura_incompleta_se_detecta_por_causa_o_gold_discutible_faltante_o_raro():
    filas = _filas()
    filas[0]["causa"] = ""
    filas[2]["gold_discutible"] = ""
    filas[4]["gold_discutible"] = "quizá"
    est = ac.lectura_incompleta(filas)
    assert est["completa"] is False and est["leidas_sin_causa"] == 1 and est["leidas_sin_gold_discutible"] == 1 and est["valores_de_gold_discutible_no_reconocidos"] == ["quizá"]
    filas2 = _filas()
    filas2[5]["causa"] = "FN1"                                                                 # una fila fuera de la muestra que alguien codificó: se ignora y se informa
    est2 = ac.lectura_incompleta(filas2)
    assert est2["completa"] is True and est2["no_leidas_con_codificacion_ignorada"] == 1
    assert ac.analizar(filas2, ["R-gpt", "F-claude"], "E-robertalex")["por_brazo"]["F-claude"]["con_causa"] == 2


def test_se_rechaza_una_causa_cuya_familia_no_coincide_con_el_tipo_de_error_salvo_g():
    filas = _filas()
    assert ac.lectura_incompleta(filas)["causas_incoherentes_con_el_tipo_de_error"] == []              # G con tipo FN y FN1 con FN son válidos
    filas[7]["causa"] = "FN1"                                                                          # fila CT codificada FN1 (el caso real de la primera corrida)
    est = ac.lectura_incompleta(filas)
    assert est["completa"] is False and est["causas_incoherentes_con_el_tipo_de_error"] == [("x:4", "E-robertalex", "CT", "FN1")]
    filas[7]["causa"] = "G"
    assert ac.lectura_incompleta(filas)["completa"] is True
    filas[5]["causa"] = "FN1"                                                                          # una fila NO leída no se valida (se ignora)
    assert ac.lectura_incompleta(filas)["completa"] is True


def test_la_composicion_separa_misma_clave_de_misma_prediccion_y_se_agrega_sin_guardian(tmp_path):
    filas = _filas()
    for f in filas:
        f["pred_tipo"], f["pred_destinatario"] = "mandato", "operador"
    filas[3]["pred_tipo"] = "habilitacion"                                                             # x:1: misma clave en R-gpt y F-claude pero distinta predicción
    filas[6]["pred_tipo"] = "habilitacion"                                                             # E-robertalex en x:0 (clave FN): distinta de R-gpt
    c = ac.composicion(filas, ["R-gpt", "F-claude"], "E-robertalex")
    assert c["claves"] == 5 and c["claves_por_numero_de_sistemas"] == {"1": 3, "2": 1, "3": 1}
    assert c["llm_claves_compartidas"] == 2 and c["llm_compartidas_misma_prediccion"] == 1 and c["llm_compartidas_distinta_prediccion"] == 1
    assert c["claves_por_combinacion"]["E-robertalex + F-claude + R-gpt"] == 1
    assert c["e_comparaciones_con_un_llm"] == 2 and c["e_comparaciones_misma_prediccion"] == 0
    # se agrega a un análisis ya generado sin abrir el guardián, y solo si la hoja es la de la corrida
    arch = tmp_path / "hoja.csv"
    _escribir(arch, filas)
    sal = tmp_path / "salida"
    sal.mkdir()
    (sal / "errores_por_causa_y_brazo.csv").write_text("c\n", encoding="utf-8")
    (sal / "analisis_errores.json").write_text(json.dumps({"archivo_fuente_sha256": ac._sha(arch.read_bytes())}), encoding="utf-8")
    assert ac.agregar_composicion(arch, sal, ["R-gpt", "F-claude"])["claves"] == 5
    assert json.loads((sal / "analisis_errores.json").read_text(encoding="utf-8"))["composicion"]["llm_claves_compartidas"] == 2
    (sal / "analisis_errores.json").write_text(json.dumps({"archivo_fuente_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ac.ArchivoInvalido):
        ac.agregar_composicion(arch, sal, ["R-gpt", "F-claude"])


def test_el_analisis_cuenta_por_causa_y_brazo_compartidos_exclusivos_y_gold_discutible():
    r = ac.analizar(_filas(), ["R-gpt", "F-claude"], "E-robertalex")
    assert r["codigos"] == ["CT2", "FN1", "FP2"]
    rg, fc, e = r["por_brazo"]["R-gpt"], r["por_brazo"]["F-claude"], r["por_brazo"]["E-robertalex"]
    assert (rg["errores"], rg["leidas"], rg["con_causa"], rg["compartidos"], rg["exclusivos"]) == (3, 3, 3, 2, 1)
    assert rg["causas"] == {"CT2": 0, "FN1": 2, "FP2": 1} and rg["causas_pct_de_las_leidas"]["FN1"] == 66.7
    assert rg["gold_discutible"] == {"sí": 1, "no": 1, "dudoso": 1} and rg["gold_discutible_pct_de_las_leidas"] == {"sí": 33.3, "no": 33.3, "dudoso": 33.3} and rg["compartidos_pct"] == 66.7
    assert fc["gold_discutible"] == {"sí": 1, "no": 1, "dudoso": 0} and fc["gold_discutible_pct_de_las_leidas"]["sí"] == 50.0
    assert (e["errores"], e["leidas"], e["no_leidas"], e["con_causa"], e["compartidos_pct"]) == (3, 3, 0, 3, None)
    c = r["compartidos"]
    assert (c["errores"], c["leidos"], c["con_la_misma_causa_en_los_dos_brazos"], c["con_el_mismo_gold_discutible_en_los_dos_brazos"]) == (2, 2, 2, 2)
    assert c["gold_discutible"] == {"sí": 1, "no": 1, "dudoso": 0} and c["causas"] == {"FN1": 1, "FP2": 1}


def test_el_perfil_de_los_llm_usa_errores_unicos_leidos_y_se_compara_con_e_robertalex():
    p = ac.analizar(_filas(), ["R-gpt", "F-claude"], "E-robertalex")["perfil"]
    assert p["llm_errores_unicos_leidos"] == 3 and p["llm_con_causa"] == 3 and p["llm_causas"] == {"CT2": 0, "FN1": 2, "FP2": 1}      # los dos compartidos cuentan una vez; la no leída no entra
    assert p["llm_gold_discutible"] == {"sí": 1, "no": 1, "dudoso": 1}
    assert p["e_errores_leidos"] == 3 and p["e_con_causa"] == 3 and p["e_causas"] == {"CT2": 1, "FN1": 2, "FP2": 0}
    assert p["e_errores_que_tambien_son_error_de_un_llm"] == 1 and p["comparable"] is False and "menos de 10" in p["aviso"]


def test_la_estructura_se_verifica_contra_las_etiquetas_sin_mirar_el_texto():
    gold = {f"x:{i}": SI_M for i in range(4)}
    docs = {i: "d0" for i in gold}
    pred = {"R-gpt": {"x:0": NO, "x:1": NO, "x:2": SI_M, "x:3": SI_M}, "F-claude": {"x:0": NO, "x:1": SI_M, "x:2": SI_M, "x:3": SI_M}, "E-robertalex": {i: NO for i in gold}}
    esp = ac.filas_esperadas(gold, docs, pred, ["R-gpt", "F-claude"], "E-robertalex")
    assert ("x:0", "R-gpt", "FN", "sí") in esp and ("x:0", "F-claude", "FN", "sí") in esp and ("x:1", "R-gpt", "FN", "no") in esp
    assert len([e for e in esp if e[1] == "E-robertalex"]) == 4
    filas = [{"frag_id": a, "brazo": b, "tipo_error": c, "compartido": d, "muestra": "sí", "causa": "", "gold_discutible": ""} for a, b, c, d in esp]
    assert ac.verificar_estructura(filas, esp)["coincide_con_las_etiquetas"] is True
    assert ac.verificar_estructura(filas[:-1], esp)["coincide_con_las_etiquetas"] is False and ac.verificar_estructura(filas + [filas[0]], esp)["sin_duplicados"] is False


def test_se_lee_solo_lo_usado_y_se_rechaza_el_archivo_con_otro_separador_o_codificacion(tmp_path):
    ok = tmp_path / "ok.csv"
    _escribir(ok, _filas())
    leidas = ac.leer_codificacion(ok)
    assert len(leidas) == 9 and set(leidas[0]) == set(ac.USADAS) and "TEXTO SECRETO" not in json.dumps(leidas) and "NOTA PRIVADA" not in json.dumps(leidas)
    pc = tmp_path / "pc.csv"
    _escribir(pc, _filas(), delim=";")
    with pytest.raises(ac.ArchivoInvalido, match="normal"):
        ac.leer_codificacion(pc)
    cp = tmp_path / "cp.csv"
    _escribir(cp, [_fila("x:0", "R-gpt", "FN", "sí", causa="FN1", texto="Dirección Ejecutiva, resolución")], codificacion="cp1252", delim=";")
    with pytest.raises(ac.ArchivoInvalido, match="UTF-8|normal"):
        ac.leer_codificacion(cp)


def test_normalizar_pasa_cp1252_con_punto_y_coma_a_utf8_con_coma_sin_cambiar_celdas(tmp_path):
    origen = tmp_path / "excel.csv"
    filas = [_fila("x:0", "R-gpt", "FN", "sí", causa="FN1", texto="Dirección, «resolución»; año"), _fila("x:1", "R-gpt", "FP", "no", texto="otro")]
    _escribir(origen, filas, codificacion="cp1252", delim=";")
    destino = tmp_path / "norm.csv"
    info = ac.normalizar(origen, destino)
    assert info == {"codificacion_original": "cp1252", "separador_original": ";", "filas": 2}
    assert destino.read_bytes().startswith(b"\xef\xbb\xbf")
    with open(destino, encoding="utf-8-sig", newline="") as fh:
        leidas = list(csv.DictReader(fh))
    assert [dict(r) for r in leidas] == [{k: v for k, v in f.items()} for f in filas]                # ninguna celda cambió
    assert len(ac.leer_codificacion(destino)) == 2 and origen.read_bytes()[:3] != b"\xef\xbb\xbf"       # el original no se tocó


def _montar(tmp_path, completa=True):
    e = tmp_path / "e"
    (e / "predicciones").mkdir(parents=True)
    ids = [f"x:{i}" for i in range(6)]
    (e / "gold.json").write_text(json.dumps([{"frag_id": i, "doc_id": "d0", "decision": SI_M} for i in ids]), encoding="utf-8")
    pr = {"R-gpt": [NO, NO, SI_M, SI_M, SI_M, SI_M], "F-claude": [NO, NO, SI_M, SI_M, SI_M, NO], "E-robertalex": [NO] * 6}
    for b, ps in pr.items():
        (e / "predicciones" / f"{b}.jsonl").write_text("\n".join(json.dumps({"frag_id": i, "prediccion": p, "costo_usd": 0.0}) for i, p in zip(ids, ps)), encoding="utf-8")
    gold, docs = ef._leer_gold(e / "gold.json")
    pred, _ = ef._leer_predicciones(e / "predicciones")
    esp = sorted(ac.filas_esperadas(gold, docs, pred, ["R-gpt", "F-claude"], "E-robertalex"))
    filas = [_fila(i, b, t, c, causa="FN1" if (completa or c == "sí") else "", g="G" if (completa or c == "sí") else "") for i, b, t, c in esp]
    privado = tmp_path / "privado"
    privado.mkdir()
    _escribir(privado / "errores_lectura.csv", filas)
    return e, privado / "errores_lectura.csv", esp


def test_el_comando_usa_el_guardian_con_analisis_post_eval_y_no_imprime_texto_ni_etiquetas(tmp_path, capsys, monkeypatch):
    e, archivo, esp = _montar(tmp_path)
    llamadas = []
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: llamadas.append((a, k)))
    rc = ac.main(["--archivo", str(archivo), "--gold-final", str(e / "gold.json"), "--predicciones", str(e / "predicciones"), "--salida", str(tmp_path / "sal")])
    fuera = capsys.readouterr().out
    assert rc == 0 and len(llamadas) == 1 and llamadas[0][0][1] == "analisis_post_eval" and llamadas[0][1].get("gold") is True
    assert "TEXTO SECRETO" not in fuera and "NOTA PRIVADA" not in fuera and "Resolución" not in fuera and "FN1" not in fuera and json.loads(fuera)["estructura"]["coincide_con_las_etiquetas"] is True
    salida = tmp_path / "sal"
    assert (salida / "analisis_errores.json").is_file() and (salida / "errores_por_causa_y_brazo.csv").is_file() and (salida / "MANIFEST_analisis_errores.json").is_file()
    assert "TEXTO SECRETO" not in (salida / "analisis_errores.json").read_text(encoding="utf-8")


def test_con_la_lectura_incompleta_se_niega_antes_de_abrir_el_guardian_y_no_deja_linea_en_el_log(tmp_path, capsys, monkeypatch):
    e, archivo, esp = _montar(tmp_path, completa=False)                  # las filas no compartidas con muestra = sí quedan sin causa
    llamadas = []
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: llamadas.append(a))
    rc = ac.main(["--archivo", str(archivo), "--gold-final", str(e / "gold.json"), "--predicciones", str(e / "predicciones"), "--salida", str(tmp_path / "sal")])
    err = capsys.readouterr().err
    assert rc == 2 and "incompleta" in err and "TEXTO SECRETO" not in err and llamadas == [] and not (tmp_path / "sal").exists()


def test_se_niega_si_las_filas_no_son_las_esperadas_o_si_el_archivo_esta_dentro_del_repo(tmp_path, monkeypatch):
    e, archivo, esp = _montar(tmp_path)
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: None)
    filas = ac.leer_codificacion(archivo)
    alterado = [_fila(f["frag_id"], f["brazo"], f["tipo_error"], f["compartido"], causa="FN1", g="no") for f in filas[:-1]]
    _escribir(archivo, alterado)
    with pytest.raises(ac.ArchivoInvalido, match="no son las esperadas"):
        ac.correr(archivo, e / "gold.json", e / "predicciones", tmp_path / "sal", ["R-gpt", "F-claude"])
    with pytest.raises(ef.EvaluacionNoAutorizada):
        ac.correr(Path(guard.RAIZ) / "reports" / "errores.csv", e / "gold.json", e / "predicciones", tmp_path / "sal", ["R-gpt", "F-claude"])


def _modulo(nombre):
    import importlib.util
    ruta = Path(__file__).resolve().parent.parent / "paper" / nombre
    spec = importlib.util.spec_from_file_location(nombre[:-3] + "_prueba", ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_los_macros_de_errores_salen_del_json_agregado_sin_cifras_a_mano():
    v = _modulo("generar_valores_resultados.py").macros_errores(ac.analizar(_filas(), ["R-gpt", "F-claude"], "E-robertalex"))
    assert (v["err:n:R-gpt"], v["err:leidas:R-gpt"], v["err:noleidas:R-gpt"], v["err:causa:R-gpt"], v["err:comp:R-gpt"], v["err:excl:R-gpt"]) == ("3", "3", "0", "3", "2", "1")
    assert (v["err:n:F-claude"], v["err:leidas:F-claude"], v["err:noleidas:F-claude"]) == ("3", "2", "1")
    assert v["err:comp-pct:R-gpt"] == "66,7" and v["err:comp-pct:E-robertalex"] == "n.c." and v["err:g-si:R-gpt"] == "1" and v["err:g-si-pct:F-claude"] == "50,0" and v["err:g-dud:R-gpt"] == "1"
    assert (v["err:comp-errores"], v["err:comp-leidos"], v["err:comp-g-si"], v["err:comp-g-no"], v["err:comp-misma-causa"]) == ("2", "2", "1", "1", "2")
    assert (v["err:llm-unicos"], v["err:llm-causa"]) == ("3", "3") and v["err:cod:FN1:llm"] == "2" and v["err:cod:CT2:E-robertalex"] == "1" and v["err:cod-pct:FN1:llm"] == "66,7"
    assert v["err:e-solape-llm"] == "1" and v["err:e-comparable"] == "no"


def test_las_tablas_de_errores_llevan_solo_conteos_y_porcentajes_y_separan_los_no_leidos():
    t = _modulo("generar_tablas_finales.py")
    a = ac.analizar(_filas(), ["R-gpt", "F-claude"], "E-robertalex")
    completa, resumen = t.tabla_errores_causas(a), t.tabla_errores_resumen(a)
    assert "FN1 & 2 & 1 & 2 & 2 \\\\" in completa and "No le\\'idos (fuera de la muestra) & 0 & 1 & 0 & --- \\\\" in completa and "Le\\'idos & 3 & 2 & 3 & 3 \\\\" in completa
    assert "Compartidos (R-gpt y F-claude) & 2 & 2 & --- & 2 \\\\" in completa and "Gold discutible: s\\'i & 1 & 1 & 1 & 1 \\\\" in completa and "Gold discutible: dudoso & 1 & 0 & 1 & 1 \\\\" in completa
    assert "FN1 & 2 & 1 & 2 & 5 \\\\" in resumen and "Errores le\\'idos & 3 & 2 & 3 & 8 \\\\" in resumen and "Compartidos & 2 & 2 & --- & 4 \\\\" in resumen and "Gold discutible (s\\'i) & 1 & 1 & 1 & 3 \\\\" in resumen
    assert "frag_id" not in resumen and "x:" not in resumen
    assert "TEXTO SECRETO" not in completa + resumen and "NOTA PRIVADA" not in completa + resumen



def _filas_con_g():
    """La causa G (la autora lee que el sistema acierta y el gold no) va con gold_discutible = sí y conserva el tipo_error original."""
    return [_fila("x:0", "R-gpt", "FN", "sí", causa="G", g="G"), _fila("x:0", "F-claude", "FN", "sí", causa="G", g="sí"),
            _fila("x:1", "R-gpt", "FP", "sí", causa="FP2", g="no"), _fila("x:1", "F-claude", "FP", "sí", causa="FP2", g="no"),
            _fila("x:2", "R-gpt", "FN", "no", causa="G", g="sí"), _fila("x:3", "F-claude", "CT", "no", causa="CT2", g="dudoso"),
            _fila("x:4", "E-robertalex", "CT", "no aplica", causa="G", g="sí"), _fila("x:5", "E-robertalex", "FN", "no aplica", causa="FN1", g="no")]


def test_la_causa_g_se_cuenta_por_brazo_y_en_compartidos_frente_a_exclusivos():
    r = ac.analizar(_filas_con_g(), ["R-gpt", "F-claude"], "E-robertalex")
    assert r["por_brazo"]["R-gpt"]["causa_g"] == {"total": 2, "compartidos": 1, "exclusivos": 1}
    assert r["por_brazo"]["F-claude"]["causa_g"] == {"total": 1, "compartidos": 1, "exclusivos": 0}
    assert r["por_brazo"]["E-robertalex"]["causa_g"] == {"total": 1, "compartidos": 0, "exclusivos": 0}                       # los de E son «no aplica»: ni compartidos ni exclusivos
    assert r["por_brazo"]["R-gpt"]["causas_compartidos"]["G"] == 1 and r["por_brazo"]["R-gpt"]["causas_exclusivos"]["G"] == 1 and r["por_brazo"]["R-gpt"]["causas_compartidos"]["FP2"] == 1


def test_el_perfil_se_da_con_y_sin_la_causa_g_para_los_llm_y_para_e_robertalex():
    p = ac.analizar(_filas_con_g(), ["R-gpt", "F-claude"], "E-robertalex")["perfil"]
    assert p["llm_errores_unicos_leidos"] == 4 and p["llm_con_causa"] == 4 and p["llm_causa_g"] == 2 and p["llm_n_sin_g"] == 2           # x:0 (compartido) cuenta una vez
    assert p["llm_causas_sin_g"] == {"CT2": 1, "FN1": 0, "FP2": 1} and p["llm_causas_sin_g_pct"]["CT2"] == 50.0
    assert p["e_causa_g"] == 1 and p["e_n_sin_g"] == 1 and p["e_causas_sin_g"] == {"CT2": 0, "FN1": 1, "FP2": 0} and p["e_causas_sin_g_pct"]["FN1"] == 100.0


def test_los_macros_y_la_tabla_incluyen_la_causa_g():
    a = ac.analizar(_filas_con_g(), ["R-gpt", "F-claude"], "E-robertalex")
    v = _modulo("generar_valores_resultados.py").macros_errores(a)
    assert (v["err:gcausa:R-gpt"], v["err:gcausa-comp:R-gpt"], v["err:gcausa-excl:R-gpt"]) == ("2", "1", "1") and v["err:gcausa:E-robertalex"] == "1"
    assert (v["err:llm-gcausa"], v["err:llm-sing"], v["err:e-gcausa"], v["err:e-sing"]) == ("2", "2", "1", "1") and v["err:cod-sing:CT2:llm"] == "1" and v["err:cod-sing-pct:FN1:E-robertalex"] == "100,0"
    t = _modulo("generar_tablas_finales.py")
    assert "Causa G: compartidos & 1 & 1 & --- & --- \\\\" in t.tabla_errores_causas(a) and "Causa G: exclusivos & 1 & 0 & --- & --- \\\\" in t.tabla_errores_causas(a)
    assert "G & 2 & 1 & 1 & 4 \\\\" in t.tabla_errores_resumen(a) and "Errores le\\'idos & 3 & 3 & 2 & 8 \\\\" in t.tabla_errores_resumen(a)



def test_los_macros_de_totales_suman_las_filas_leidas_de_todos_los_sistemas():
    v = _modulo("generar_valores_resultados.py").macros_errores(ac.analizar(_filas_con_g(), ["R-gpt", "F-claude"], "E-robertalex"))
    assert v["err:leidas-total"] == "8" and v["err:cod-tot:G"] == "4" and v["err:cod-tot:FP2"] == "2" and v["err:cod-tot:CT2"] == "1" and v["err:cod-tot:FN1"] == "1"
    assert (v["err:ct-total"], v["err:fp-total"], v["err:fn-total"]) == ("1", "2", "1")


def test_los_identificadores_van_en_el_json_para_el_anexo_de_la_tesis_sin_texto():
    r = ac.analizar(_filas_con_g(), ["R-gpt", "F-claude"], "E-robertalex")
    ids = r["identificadores"]
    assert set(ids) == {"CT2", "FN1", "FP2", "G"} and [d["frag_id"] for d in ids["G"]] == ["x:0", "x:0", "x:2", "x:4"]
    assert ids["G"][0] == {"frag_id": "x:0", "brazo": "F-claude", "tipo_error": "FN", "compartido": "sí", "gold_discutible": "sí"}
    assert "TEXTO SECRETO" not in json.dumps(r) and "NOTA PRIVADA" not in json.dumps(r)



# ---------------------------------------------------------------- errores distintos, totales por sistema, tabla cruzada y recuento estructural de CT2
SI_P = {"es_obligacion": "si", "pares": [{"tipo": "prohibicion", "destinatario": "operador"}]}
SI_DOS = {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": "operador"}, {"tipo": "prohibicion", "destinatario": "operador"}]}
SI_UNO_EV = dict(SI_P, evidencia=["Se prohíbe el tendido aéreo"])
SI_DOS_EV = dict(SI_P, evidencia=["Se prohíbe el tendido aéreo", "deberán suscribir acuerdos"])


def test_las_revisiones_y_los_errores_distintos_se_cuentan_aparte_y_g_da_revisiones_y_fragmentos():
    r = ac.analizar(_filas_con_g(), ["R-gpt", "F-claude"], "E-robertalex")
    d = r["distintos"]
    assert d["revisiones"] == 8 and d["errores_distintos"] == 6                                  # x:0 FN y x:1 FP compartidos cuentan una vez; x:2, x:3, x:4 y x:5 son otros
    assert d["causa_g_revisiones"] == 4 and d["causa_g_fragmentos_distintos"] == 3              # G en x:0 (R y F), x:2 y x:4
    assert "dos revisiones" in d["nota"]


def test_los_totales_por_sistema_salen_de_las_etiquetas_y_las_predicciones_guardadas():
    gold = {f"x:{i}": SI_M for i in range(4)}
    docs = {i: "d0" for i in gold}
    pred = {"R-gpt": {"x:0": NO, "x:1": NO, "x:2": SI_P, "x:3": SI_M}, "F-claude": {i: SI_M for i in gold}, "E-robertalex": {"x:0": SI_M, "x:1": SI_M, "x:2": SI_M, "x:3": NO}}
    t = ac.totales_por_brazo(gold, docs, pred, ["R-gpt", "F-claude", "E-robertalex"])
    assert t["R-gpt"] == {"FP": 0, "FN": 2, "CT": 1, "total": 3, "fragmentos_del_conjunto": 4} and t["F-claude"]["total"] == 0 and t["E-robertalex"] == {"FP": 0, "FN": 1, "CT": 0, "total": 1, "fragmentos_del_conjunto": 4}


def test_la_tabla_cruzada_marca_que_los_conteos_por_causa_son_de_la_muestra_y_lleva_los_totales():
    totales = {"R-gpt": {"FP": 1, "FN": 2, "CT": 3, "total": 6, "fragmentos_del_conjunto": 134}, "F-claude": {"FP": 0, "FN": 1, "CT": 1, "total": 2, "fragmentos_del_conjunto": 134},
               "E-robertalex": {"FP": 5, "FN": 6, "CT": 7, "total": 18, "fragmentos_del_conjunto": 134}}
    a = ac.analizar(_filas_con_g(), ["R-gpt", "F-claude"], "E-robertalex", totales=totales)
    assert "NO son tasas comparables" in a["cruzada"]["nota"]
    t = _modulo("generar_tablas_finales.py").tabla_errores_cruzada(a)
    assert "Errores en el conjunto: total & 6 & 2 & 18 \\\\" in t and "Falsos positivos & 1 & 0 & 5 \\\\" in t and "Revisiones le\\'idas & 3 & 3 & 2 \\\\" in t and "Causa G (en las le\\'idas) & 2 & 1 & 1 \\\\" in t
    v = _modulo("generar_valores_resultados.py").macros_errores(a)
    assert v["err:tot134:R-gpt"] == "6" and v["err:fp134:E-robertalex"] == "5" and v["err:distintos"] == "6" and v["err:g-revisiones"] == "4" and v["err:g-fragmentos"] == "3"


def test_el_recuento_de_ct2_usa_solo_la_estructura_de_la_salida_y_las_etiquetas_sin_leer_texto():
    gold = {"x:0": SI_DOS, "x:1": SI_M, "x:2": SI_DOS}
    pred = {"R-gpt": {"x:0": SI_UNO_EV, "x:1": SI_DOS_EV}, "F-claude": {"x:2": dict(SI_DOS, evidencia="una sola cadena")}}
    filas = [_fila("x:0", "R-gpt", "CT", "no", causa="CT2", g="no"), _fila("x:1", "R-gpt", "CT", "no", causa="CT2", g="no"), _fila("x:2", "F-claude", "CT", "no", causa="CT2", g="no"),
             _fila("x:3", "F-claude", "FP", "no", causa="FP2", g="no"), _fila("x:0", "E-robertalex", "CT", "no aplica", causa="CT2", g="no"), _fila("x:4", "R-gpt", "CT", "no", muestra="no", causa="")]
    c = ac.ct2_en_llm(filas, gold, pred, ["R-gpt", "F-claude"])
    assert (c["filas"], c["fragmentos_distintos"]) == (3, 3)                                      # E-robertalex y las filas no CT2 o no leídas no entran
    assert c["evidencia_2_o_mas"] == 1 and c["pares_pred_2_o_mas"] == 1 and c["tipos_pred_2_o_mas"] == 1    # solo x:2 (F-claude) registra dos pares; solo x:1 cita dos frases
    assert c["pares_gold_2_o_mas"] == 2 and c["gold_con_un_solo_par"] == 1 and c["pares_gold_distribucion"] == {"1": 1, "2": 2}
    assert c["por_brazo"]["R-gpt"]["filas"] == 2 and c["por_brazo"]["F-claude"]["evidencia_2_o_mas"] == 0
    assert "No se lee" in c["criterio"] or "no se lee" in c["criterio"]
    assert "tendido" not in json.dumps(c) and "TEXTO SECRETO" not in json.dumps(c)
    v = _modulo("generar_valores_resultados.py").macros_errores(ac.analizar(_filas_con_g(), ["R-gpt", "F-claude"], "E-robertalex", ct2=c))
    assert v["err:ct2-filas"] == "3" and v["err:ct2-evid2"] == "1" and v["err:ct2-pares-gold2"] == "2" and v["err:ct2-gold-pares:2"] == "2"


def test_los_macros_de_la_minoria_del_adjudicador_existen_y_salen_del_json():
    m = _modulo("generar_valores_resultados.py")
    v = m.macros_minoria({"por_eje": {"es_obligacion": {"fragmentos": 134, "en_minoria": 25}, "tipo": {"fragmentos_con_si": 59, "en_minoria": 4}, "destinatario": {"fragmentos_con_si": 59, "en_minoria": 12}}})
    assert v == {"min:es": "25", "min:es-n": "134", "min:tipo": "4", "min:tipo-n": "59", "min:dest": "12", "min:dest-n": "59"}
