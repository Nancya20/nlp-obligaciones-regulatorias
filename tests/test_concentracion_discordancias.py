"""Concentración por documento de las discordancias de un contraste: todo SINTÉTICO; ni gold ni predicciones reales; sin texto."""
import json
from pathlib import Path

import pytest

from src import guard
from src.evaluacion import concentracion_discordancias as cd
from src.evaluacion import evaluacion_final as ef

SI = {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": "operador"}]}
NO = {"es_obligacion": "no", "pares": []}
# 8 fragmentos en 3 documentos: A acierta y B falla en f1 f2 f3 (docA, docA, docB); B acierta y A falla en f4 (docC); ambos aciertan f5 f6; ambos fallan f7 f8 (no son discordancias)
GOLD = {"f1": SI, "f2": SI, "f3": SI, "f4": SI, "f5": NO, "f6": SI, "f7": SI, "f8": NO}
DOCS = {"f1": "docA", "f2": "docA", "f3": "docB", "f4": "docC", "f5": "docA", "f6": "docB", "f7": "docC", "f8": "docC"}
PRED_A = {"f1": SI, "f2": SI, "f3": SI, "f4": NO, "f5": NO, "f6": SI, "f7": NO, "f8": SI}
PRED_B = {"f1": NO, "f2": NO, "f3": NO, "f4": SI, "f5": NO, "f6": SI, "f7": NO, "f8": SI}


def test_cuenta_b_c_y_la_concentracion_por_documento_sin_nombrar_documentos():
    r = cd.concentracion(GOLD, DOCS, PRED_A, PRED_B)
    assert (r["b"], r["c"], r["n_discordancias"]) == (3, 1, 4)
    assert r["n_documentos"] == 3 and r["documentos_con_discordancia"] == 3 and r["documentos_con_b"] == 2 and r["documentos_con_c"] == 1
    assert r["maximo_en_un_documento"] == 2 and r["maximo_pct"] == 50.0 and r["distribucion_por_documento"] == [2, 1, 1] and r["tres_documentos_con_mas_pct"] == 100.0
    assert not any(k in json.dumps(r) for k in ("docA", "docB", "docC", "f1", "f2"))                 # ni identificadores ni etiquetas


def test_una_prediccion_faltante_cuenta_como_no_igual_que_en_el_contraste():
    r = cd.concentracion({"f1": SI, "f2": NO}, {"f1": "d1", "f2": "d1"}, {"f1": SI, "f2": NO}, {"f2": NO})          # B no tiene f1: «no» frente a gold «sí» es error de B
    assert (r["b"], r["c"]) == (1, 0)


def test_el_comando_pasa_por_el_guardian_con_analisis_post_eval_y_no_imprime_identificadores(tmp_path, capsys):
    d = tmp_path / "pred"
    d.mkdir()
    for b, p in (("R-gpt", PRED_A), ("E-robertalex", PRED_B)):
        (d / f"{b}.jsonl").write_text("\n".join(json.dumps({"frag_id": i, "prediccion": x}) for i, x in p.items()), encoding="utf-8")
    gold = tmp_path / "gold_final.json"
    gold.write_text(json.dumps([{"frag_id": i, "doc_id": DOCS[i], "decision": g} for i, g in GOLD.items()]), encoding="utf-8")
    assert cd.main(["--gold-final", str(gold), "--predicciones", str(d), "--salida", str(tmp_path / "s")]) == 0
    pantalla = capsys.readouterr().out
    assert not any(x in pantalla for x in ("docA", "docB", "docC", "f1")) and '"b": 3' in pantalla
    assert "\tOK\tanalisis_post_eval\t" in Path(guard.RUTA_LOG).read_text(encoding="utf-8")
    salida = json.loads((tmp_path / "s" / "concentracion_discordancias.json").read_text(encoding="utf-8"))
    assert salida["gold_final_sha256"] and "nota" in salida


def test_se_niega_si_falta_un_brazo(tmp_path):
    d = tmp_path / "pred"
    d.mkdir()
    (d / "R-gpt.jsonl").write_text(json.dumps({"frag_id": "f1", "prediccion": SI}), encoding="utf-8")
    gold = tmp_path / "g.json"
    gold.write_text(json.dumps([{"frag_id": "f1", "doc_id": "d", "decision": SI}]), encoding="utf-8")
    with pytest.raises(ef.EvaluacionNoAutorizada):
        cd.correr(gold, d, tmp_path / "s")
