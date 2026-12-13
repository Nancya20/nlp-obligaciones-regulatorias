"""Cierre de pendientes (minoría del adjudicador, costos y tiempos, matrices de confusión, lista de errores): todo SINTÉTICO; ni gold ni predicciones reales; sin texto."""
import csv
import json
from pathlib import Path

import pytest

from src import guard
from src.evaluacion import cierre_pendientes as cp
from src.evaluacion import evaluacion_final as ef

SI = lambda *t: {"es_obligacion": "si", "pares": [{"tipo": x, "destinatario": "operador"} for x in t]}
NO = {"es_obligacion": "no", "pares": []}
GOLD = {"f1": SI("mandato"), "f2": SI("prohibicion"), "f3": NO, "f4": SI("habilitacion"), "f5": NO, "f6": {"es_obligacion": "si", "pares": [], "sin_tipo": True}}
DOCS = {i: f"doc{n % 2}" for n, i in enumerate(GOLD)}
PRED = {"f1": SI("mandato"),             # acierta
        "f2": SI("mandato"),             # confusión de tipo
        "f3": SI("mandato"),             # FP
        "f4": NO,                        # FN
        "f5": NO,                        # acierta
        "f6": "SIN_PREDICCION"}          # FN por falta de predicción (el gold es «sí» sin tipo)


def _carpeta(tmp_path, pred=PRED, brazos=("R-gpt", "B1")):
    d = tmp_path / "pred"
    d.mkdir()
    for b in brazos:
        with open(d / f"{b}.jsonl", "w", encoding="utf-8") as fh:
            for i, p in pred.items():
                fh.write(json.dumps({"frag_id": i, "prediccion": p, "costo_usd": 0.01 if b != "B1" else 0.0, "tokens_entrada": 700, "tokens_salida": 100, "latencia_s": 2.0, "intentos": 1, "desde_cache": False}) + "\n")
    (d / "PREDICCIONES_INFORME.json").write_text(json.dumps({"tiempos_s": {"R-gpt": 60.0, "B1": 0.1}, "gasto_api_usd": 0.06}), encoding="utf-8")
    return d


def test_los_errores_solo_llevan_identificadores_y_el_tipo_de_error():
    e = cp.errores(GOLD, DOCS, {"R-gpt": PRED}, ["R-gpt"])["R-gpt"]
    assert {(x["frag_id"], x["tipo_de_error"]) for x in e} == {("f2", "CONFUSION_TIPO"), ("f3", "FP"), ("f4", "FN"), ("f6", "FN")}
    assert [x for x in e if x["frag_id"] == "f6"][0]["sin_prediccion"] == "si"
    assert all(set(x) == {"frag_id", "doc_id", "brazo", "tipo_de_error", "sin_prediccion"} for x in e)       # nada de texto ni de etiquetas
    with pytest.raises(ef.EvaluacionNoAutorizada):
        cp.errores(GOLD, DOCS, {"R-gpt": PRED}, ["F-claude"])


def test_las_matrices_cuentan_es_obligacion_y_tipo_solo_con_gold_si_con_tipo():
    m = cp.matrices(GOLD, {"R-gpt": PRED})["R-gpt"]
    assert m["es_obligacion"] == {"no|no": 1, "no|si": 1, "si|SIN_PREDICCION": 1, "si|no": 1, "si|si": 2}
    assert m["tipo"] == {"mandato|mandato": 1, "prohibicion|mandato": 1, "habilitacion|ninguno": 1}              # f6 (sin tipo) queda fuera


def test_el_eda_del_gold_solo_trae_conteos():
    gold = {**GOLD, "f7": SI("mandato", "habilitacion"), "f8": {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": None}]}}
    docs = {**DOCS, "f7": "doc0", "f8": "doc1"}
    e = cp.eda_gold(gold, docs)
    assert e["n_fragmentos"] == 8 and e["n_documentos"] == 2 and e["es_obligacion"] == {"si": 6, "no": 2} and e["si_sin_tipo"] == 1
    assert e["fragmentos_por_tipo"] == {"habilitacion": 2, "mandato": 3, "prohibicion": 1} and e["fragmentos_con_varios_tipos"] == 1
    assert e["pares_por_destinatario"] == {"operador": 5, "vacio": 1} and e["pares_tipo_x_destinatario"]["mandato|vacio"] == 1
    assert e["fragmentos_por_documento"] == {"min": 4, "mediana": 4.0, "max": 4}
    assert not any(k in json.dumps(e) for k in ("f1", "f2", "frag_"))                # sin identificadores


def test_costos_y_tiempos_salen_de_las_predicciones_y_del_informe(tmp_path):
    d = _carpeta(tmp_path)
    c = cp.costos_y_tiempos(d, d / "PREDICCIONES_INFORME.json", 6)
    assert c["R-gpt"]["costo_usd"] == 0.06 and c["R-gpt"]["tiempo_pared_s_por_fragmento"] == 10.0 and c["R-gpt"]["latencia_media_por_llamada_s"] == 2.0 and c["B1"]["costo_usd"] == 0.0
    assert c["_total"]["costo_usd"] == 0.06


def test_la_minoria_sale_del_informe_de_integracion_y_se_niega_si_falta(tmp_path):
    ok = tmp_path / "i.json"
    ok.write_text(json.dumps({"adjudicacion": {"adjudicador_en_minoria": {"es_obligacion": {"fragmentos": 134, "en_minoria": 3}}}}), encoding="utf-8")
    assert cp.minoria_del_adjudicador(ok)["por_eje"]["es_obligacion"]["en_minoria"] == 3
    mal = tmp_path / "m.json"
    mal.write_text("{}", encoding="utf-8")
    with pytest.raises(ef.EvaluacionNoAutorizada):
        cp.minoria_del_adjudicador(mal)


def test_el_comando_pasa_por_el_guardian_con_analisis_post_eval_y_no_imprime_etiquetas(tmp_path, capsys):
    d = _carpeta(tmp_path)
    gold = tmp_path / "gold_final.json"
    gold.write_text(json.dumps([{"frag_id": i, "doc_id": DOCS[i], "decision": g} for i, g in GOLD.items()]), encoding="utf-8")
    inf = tmp_path / "informe_integracion.json"
    inf.write_text(json.dumps({"adjudicacion": {"adjudicador_en_minoria": {"es_obligacion": {"fragmentos": 6, "en_minoria": 1}}}}), encoding="utf-8")
    rf = tmp_path / "resultados_finales.json"
    rf.write_text(json.dumps({"brazos": {"R-gpt": {"es_obligacion": [{"clase": "si", "soporte": 3, "tp": 1, "fp": 1, "fn": 2, "precision": 0.5, "recall": 0.33, "f1": 0.4}], "tipo": []}}}), encoding="utf-8")
    priv = tmp_path / "privado"
    rc = cp.main(["--gold-final", str(gold), "--predicciones", str(d), "--resultados", str(rf), "--informe-integracion", str(inf), "--salida", str(tmp_path / "s"), "--privado", str(priv), "--brazos-errores", "R-gpt"])
    pantalla = capsys.readouterr().out
    assert rc == 0 and "mandato" not in pantalla and "FP" not in pantalla and "CONFUSION" not in pantalla                    # nada de etiquetas ni de errores por pantalla
    log = Path(guard.RUTA_LOG).read_text(encoding="utf-8")
    assert "\tOK\tanalisis_post_eval\t" in log and "\teval_final\t" not in log
    filas = list(csv.DictReader(open(priv / "errores_para_lectura_R-gpt.csv", encoding="utf-8")))
    assert len(filas) == 4 and set(filas[0]) == {"frag_id", "doc_id", "brazo", "tipo_de_error", "sin_prediccion"}
    for n in ("minoria_del_adjudicador.json", "costos_y_tiempos.json", "costos_y_tiempos.csv", "matrices_de_confusion.json", "matrices_de_confusion.csv", "precision_recall_por_clase.csv"):
        assert (tmp_path / "s" / n).is_file()
