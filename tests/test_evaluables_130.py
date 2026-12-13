"""Resultado sobre los fragmentos evaluables en tipo (descriptivo): excluye los «sí» sin tipo con mayoría y respeta el guardián. Todo SINTÉTICO."""
import json

from src import guard
from src.banco.corrida import SIN_PREDICCION
from src.evaluacion import evaluables_130 as ev

SI_M = {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": "operador"}]}
SI_P = {"es_obligacion": "si", "pares": [{"tipo": "prohibicion", "destinatario": "operador"}]}
SI_ST = {"es_obligacion": "si", "pares": [], "sin_tipo": True}
NO = {"es_obligacion": "no", "pares": []}
IDS = [f"tel-x:{i:03d}" for i in range(8)]
DOCS = {i: f"d{k // 2}" for k, i in enumerate(IDS)}


def _montar(tmp_path):
    gold = [SI_M, SI_ST, NO, NO, SI_P, SI_P, SI_ST, NO]                     # 2 «sí» sin tipo: 6 evaluables
    e = tmp_path / "e"
    (e / "predicciones").mkdir(parents=True)
    (e / "gold_final.json").write_text(json.dumps([{"frag_id": i, "doc_id": DOCS[i], "decision": d} for i, d in zip(IDS, gold)]), encoding="utf-8")
    perfecto = [SI_M, SI_M, NO, NO, SI_P, SI_P, SI_M, NO]
    malo = [SI_P, SI_M, SI_M, NO, SI_P, SI_P, NO, NO]                       # falla 0 (tipo), 2 (extracción) y 6 (extracción, pero excluido)
    for b, preds in (("B1", perfecto), ("Z-gpt", malo)):
        filas = [{"frag_id": i, "prediccion": p, "costo_usd": 0.0} for i, p in zip(IDS, preds)]
        (e / "predicciones" / f"{b}.jsonl").write_text("\n".join(json.dumps(f) for f in filas), encoding="utf-8")
    return e


def test_excluye_los_si_sin_tipo_y_cuenta_el_resto(tmp_path, monkeypatch):
    e = _montar(tmp_path)
    llamadas = []
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: llamadas.append(a))
    r = ev.correr(e / "gold_final.json", e / "predicciones", tmp_path / "sal", n_boot=200)["evaluables"]
    assert llamadas and r["n_fragmentos"] == 6 and r["n_excluidos_solo_extraccion"] == 2 and r["n_no"] == 3 and r["n_si_con_tipo"] == 3
    assert r["brazos"]["B1"]["completo"]["aciertos"] == 6 and r["brazos"]["B1"]["extraccion"]["proporcion"] == 1.0
    z = r["brazos"]["Z-gpt"]
    assert z["completo"]["aciertos"] == 4 and z["extraccion"]["aciertos"] == 5                # el fragmento 6 (excluido) no cuenta aunque falle
    assert 0.0 <= z["completo"]["ic95_lo"] <= z["completo"]["proporcion"] <= z["completo"]["ic95_hi"] <= 1.0


def test_sin_prediccion_cuenta_como_no_y_se_escribe_manifiesto(tmp_path, monkeypatch):
    e = _montar(tmp_path)
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: None)
    gold, docs = ev.ef._leer_gold(e / "gold_final.json")
    r = ev.por_brazo(gold, docs, {"X": {}}, n_boot=100)
    assert r["brazos"]["X"]["completo"]["aciertos"] == 3                                      # solo los 3 «no» aciertan con SIN_PREDICCION
    ev.correr(e / "gold_final.json", e / "predicciones", tmp_path / "sal", n_boot=100)
    assert (tmp_path / "sal" / "MANIFEST_evaluables_130.json").is_file() and SIN_PREDICCION
