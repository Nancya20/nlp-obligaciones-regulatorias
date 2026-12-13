"""«Completo» por brazo (descriptivo, declarado): aciertos del criterio `completo`, IC por documento, tres conjuntos, sin tocar el gold ni resultados_finales. Todo SINTÉTICO."""
import hashlib
import json
from pathlib import Path

import pytest

from src import guard
from src.banco.corrida import SIN_PREDICCION
from src.evaluacion import completo_descriptivo as cd
from src.evaluacion import evaluacion_final as ef

SI_M = {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": "operador"}]}
SI_P = {"es_obligacion": "si", "pares": [{"tipo": "prohibicion", "destinatario": "operador"}]}
NO = {"es_obligacion": "no", "pares": []}
IDS = [f"tel-x:{i:03d}" for i in range(8)]
DOCS = {i: f"d{k // 2}" for k, i in enumerate(IDS)}                     # 4 documentos de 2 fragmentos


def _montar(tmp_path):
    gold = [SI_M, SI_M, NO, NO, SI_P, SI_P, SI_M, NO]
    exp = list(gold)
    exp[2], exp[5] = SI_M, NO                                              # el experto cambia dos fragmentos
    e = tmp_path / "e"
    (e / "predicciones").mkdir(parents=True)
    (e / "gold_final.json").write_text(json.dumps([{"frag_id": i, "doc_id": DOCS[i], "decision": d} for i, d in zip(IDS, gold)]), encoding="utf-8")
    (e / "gold_experto.json").write_text(json.dumps([{"frag_id": i, "doc_id": DOCS[i], "decision": d} for i, d in zip(IDS, exp)]), encoding="utf-8")
    (e / "unanimes.json").write_text(json.dumps({"frag_ids": IDS[:4]}), encoding="utf-8")
    perfecto = list(gold)
    malo = [SI_P, SI_M, NO, SI_M, SI_P, SI_P, SI_M, NO]                    # falla el 0 (tipo) y el 3 (extracción); el 6 y el 7 se escriben sin predicción
    for b, preds in (("B1", perfecto), ("Z-gpt", malo)):
        filas = [{"frag_id": i, "prediccion": (p if not (b == "Z-gpt" and i in (IDS[6], IDS[7])) else SIN_PREDICCION), "costo_usd": 0.0} for i, p in zip(IDS, preds)]
        (e / "predicciones" / f"{b}.jsonl").write_text("\n".join(json.dumps(f) for f in filas), encoding="utf-8")
    return e


def test_completo_por_brazo_con_acierto_exacto_y_sin_prediccion_como_error(tmp_path, monkeypatch):
    e = _montar(tmp_path)
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: None)
    r = cd.correr(e / "gold_final.json", e / "unanimes.json", e / "gold_experto.json", e / "predicciones", tmp_path / "sal", n_boot=200)["resultado"]
    p = r["principal"]
    assert p["n_fragmentos"] == 8 and p["n_documentos"] == 4
    assert p["brazos"]["B1"]["aciertos"] == 8 and p["brazos"]["B1"]["completo"] == 1.0 and p["brazos"]["B1"]["ic95_lo"] == p["brazos"]["B1"]["ic95_hi"] == 1.0
    z = p["brazos"]["Z-gpt"]
    assert z["aciertos"] == 5 and z["completo"] == 0.625                  # falla 0 (tipo), 3 (extracción) y 6 (sin predicción frente a un gold «sí»: error); el 7 sin predicción cuenta como «no» y acierta
    assert 0.0 <= z["ic95_lo"] <= z["completo"] <= z["ic95_hi"] <= 1.0


def test_los_tres_conjuntos_cada_uno_con_su_gold_y_el_subconjunto_unanime(tmp_path, monkeypatch):
    e = _montar(tmp_path)
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: None)
    r = cd.correr(e / "gold_final.json", e / "unanimes.json", e / "gold_experto.json", e / "predicciones", tmp_path / "sal", n_boot=200)["resultado"]
    assert r["sensibilidad_unanimes"]["n_fragmentos"] == 4 and r["gold_experto"]["n_fragmentos"] == 8
    assert r["sensibilidad_unanimes"]["brazos"]["B1"]["aciertos"] == 4                                    # B1 coincide con el gold principal
    assert r["gold_experto"]["brazos"]["B1"]["aciertos"] == 6                                              # el experto cambió 2 fragmentos: B1 los falla
    assert "Holm" in r["nota"] and "descriptiva" in r["nota"]


def test_escribe_salida_con_manifiesto_y_no_toca_el_gold_ni_las_predicciones(tmp_path, monkeypatch):
    e = _montar(tmp_path)
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: None)
    antes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in list(e.glob("*.json")) + list((e / "predicciones").glob("*.jsonl"))}
    cd.correr(e / "gold_final.json", e / "unanimes.json", e / "gold_experto.json", e / "predicciones", tmp_path / "sal", n_boot=100)
    despues = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in list(e.glob("*.json")) + list((e / "predicciones").glob("*.jsonl"))}
    assert antes == despues
    man = json.loads((tmp_path / "sal" / "MANIFEST_completo_descriptivo.json").read_text(encoding="utf-8"))
    for n, h in man.items():
        assert hashlib.sha256((tmp_path / "sal" / n).read_bytes()).hexdigest() == h
    assert "sensibilidad_unanimes" in (tmp_path / "sal" / "completo_descriptivo.csv").read_text(encoding="utf-8")


def test_pasa_por_el_guardian_con_analisis_post_eval_y_se_niega_con_fragmentos_inconsistentes(tmp_path):
    e = _montar(tmp_path)
    cd.correr(e / "gold_final.json", e / "unanimes.json", e / "gold_experto.json", e / "predicciones", tmp_path / "sal", n_boot=50)
    log = Path(guard.RUTA_LOG).read_text(encoding="utf-8")
    assert "\tOK\tanalisis_post_eval\t" in log and "\teval_final\t" not in log and "completo" in log
    corto = e / "gold_experto_corto.json"
    corto.write_text(json.dumps(json.loads((e / "gold_experto.json").read_text(encoding="utf-8"))[:-1]), encoding="utf-8")
    with pytest.raises(ef.EvaluacionNoAutorizada):
        cd.correr(e / "gold_final.json", e / "unanimes.json", corto, e / "predicciones", tmp_path / "sal2", n_boot=50)


def test_el_comando_imprime_solo_cifras(tmp_path, capsys, monkeypatch):
    e = _montar(tmp_path)
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: None)
    rc = cd.main(["--gold-final", str(e / "gold_final.json"), "--unanimes", str(e / "unanimes.json"), "--gold-experto", str(e / "gold_experto.json"), "--predicciones", str(e / "predicciones"),
                  "--salida", str(tmp_path / "sal"), "--n-boot", "50"])
    fuera = capsys.readouterr().out
    assert rc == 0 and "mandato" not in fuera and set(json.loads(fuera)) == {"principal", "sensibilidad_unanimes", "gold_experto"}
