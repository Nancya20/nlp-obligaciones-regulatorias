"""Verificación de reproducibilidad: todo SINTÉTICO; ni gold ni predicciones reales; sin texto."""
import json
import random
from pathlib import Path

from src import guard
from src.evaluacion import cierre_pendientes as cp
from src.evaluacion import evaluacion_final as ef
from src.evaluacion import verificar_reproducibilidad as vr


def _datos(n=24):
    rng = random.Random(5)
    gold = {f"d{i % 4}:{i}": ef._decision(rng) for i in range(n)}
    docs = {i: i.split(":")[0] for i in gold}
    pred = {"B1": {i: ef._ruido(g, 0.3, rng) for i, g in gold.items()}, "B2": {i: ef._ruido(g, 0.2, rng) for i, g in gold.items()}}
    return gold, docs, pred


def _publicar(gold, docs, pred):
    return json.loads(json.dumps(ef.evaluar(gold, docs, pred, {}, {}, n_boot=20), default=ef._limpio)), json.loads(json.dumps(cp.matrices(gold, pred)))


def test_el_recalculo_coincide_con_lo_publicado_y_detecta_una_diferencia():
    gold, docs, pred = _datos()
    pub, mats = _publicar(gold, docs, pred)
    r = vr.verificar(gold, docs, pred, {}, pub, mats, n_boot=20)
    assert r["diferencias_totales"] == 0 and r["valores_comparados_totales"] > 100
    pub["brazos"]["B2"]["f1_es_obligacion"] += 0.1
    mats["B1"]["es_obligacion"]["si|si"] = mats["B1"]["es_obligacion"].get("si|si", 0) + 1
    r = vr.verificar(gold, docs, pred, {}, pub, mats, n_boot=20)
    assert r["brazos"]["diferencias"] == 1 and r["matrices"]["diferencias"] == 1 and r["diferencias_totales"] == 2


def test_el_comando_pasa_por_el_guardian_y_solo_imprime_conteos(tmp_path, capsys):
    gold, docs, pred = _datos()
    pub, mats = _publicar(gold, docs, pred)
    d = tmp_path / "pred"
    d.mkdir()
    for b, p in pred.items():
        (d / f"{b}.jsonl").write_text("\n".join(json.dumps({"frag_id": i, "prediccion": x}) for i, x in p.items()), encoding="utf-8")
    g = tmp_path / "gold_final.json"
    g.write_text(json.dumps([{"frag_id": i, "doc_id": docs[i], "decision": x} for i, x in gold.items()]), encoding="utf-8")
    (tmp_path / "res.json").write_text(json.dumps(pub), encoding="utf-8")
    (tmp_path / "mat.json").write_text(json.dumps(mats), encoding="utf-8")
    rc = vr.main(["--gold-final", str(g), "--predicciones", str(d), "--resultados", str(tmp_path / "res.json"), "--matrices", str(tmp_path / "mat.json"), "--salida", str(tmp_path / "s"), "--n-boot", "20"])
    pantalla = capsys.readouterr().out
    assert rc == 0 and '"diferencias_totales": 0' in pantalla and "d0:" not in pantalla
    assert "\tOK\tanalisis_post_eval\t" in Path(guard.RUTA_LOG).read_text(encoding="utf-8")
    assert (tmp_path / "s" / "verificacion_reproducibilidad.json").is_file()
