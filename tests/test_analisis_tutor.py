"""Bloque A de las observaciones del tutor (integral, diferencias con bootstrap por documento, potencia, H2, post-corte): todo SINTÉTICO; ni gold ni predicciones reales; sin texto."""
import json
from pathlib import Path

import pytest

from src import guard
from src.evaluacion import analisis_tutor as at

P = lambda *pares: {"es_obligacion": "si", "pares": [{"tipo": t, "destinatario": d} for t, d in pares]}
NO = {"es_obligacion": "no", "pares": []}


def test_el_acierto_integral_exige_el_conjunto_exacto_de_pares():
    g = P(("mandato", "operador"), ("prohibicion", "operador"))
    assert at.acierto_integral(g, P(("mandato", "operador"), ("prohibicion", "operador"))) is True
    assert at.acierto_integral(g, P(("mandato", "operador"))) is False                          # falta un par
    assert at.acierto_integral(P(("mandato", "operador")), P(("mandato", "regulador"))) is False     # mismo tipo, otro destinatario
    assert at.acierto_integral(P(("mandato", None)), P(("mandato", None))) is True               # destinatario vacío = vacío
    assert at.acierto_integral(NO, NO) is True and at.acierto_integral(NO, P(("mandato", "operador"))) is False
    assert at.acierto_integral(P(("mandato", "operador")), "SIN_PREDICCION") is False and at.acierto_integral(NO, "SIN_PREDICCION") is True
    assert at.acierto_integral({"es_obligacion": "si", "pares": [], "sin_tipo": True}, P(("mandato", "operador"))) is True    # «sí» sin tipo: solo extracción


def test_el_mcnemar_exacto_y_la_diferencia_minima_detectable():
    assert at.p_mcnemar(5, 10) == 1.0 and at.p_mcnemar(10, 10) == pytest.approx(2 / 1024) and at.p_mcnemar(0, 0) == 1.0
    m = at.diferencia_minima_detectable(10, 100, 0.05)
    assert m["discordancias_a_favor"] == 9 and m["diferencia"] == 0.08                       # con 10 discordancias se necesitan 9 de un lado (p = 0,0215)
    m2 = at.diferencia_minima_detectable(10, 100, 0.005)
    assert m2["discordancias_a_favor"] == 10 and m2["diferencia"] == 0.1                      # con alfa/10 hacen falta las 10 de 10 (p = 0,00195)
    assert at.diferencia_minima_detectable(4, 100, 0.05)["discordancias_a_favor"] is None


def _datos():
    gold, docs, a, b = {}, {}, {}, {}
    for d in range(6):
        for k in range(5):
            i = f"d{d}:{k}"
            gold[i], docs[i] = P(("mandato", "operador")), f"d{d}"
            a[i] = P(("mandato", "operador"))
            b[i] = NO if k < 3 else P(("mandato", "operador"))
    return gold, docs, {"R-gpt": a, "E-robertalex": b, "B2": b, "Z-gpt": a, "R-claude": a, "Z-claude": a, "E-beto": b}


SEL = {"mejor_E_tipo": "E-robertalex", "mejor_R_tipo": "R-gpt", "mejor_E_extraccion": "E-robertalex", "mejor_R_extraccion": "R-gpt", "mejor_E_B2": "E-robertalex", "mejor_R_B2": "R-gpt"}


def test_los_contrastes_traen_b_c_ic_por_documento_y_potencia():
    gold, docs, pred = _datos()
    r = at.contrastes_con_bootstrap(gold, docs, pred, SEL, n_boot=100)
    h3 = next(c for c in r if c["hipotesis"] == "H3")
    assert (h3["b_a_acierta_b_falla"], h3["c_a_falla_b_acierta"], h3["n"]) == (18, 0, 30) and h3["diferencia"] == 0.6 and h3["ic_excluye_cero"]
    assert h3["diferencia_minima_detectable_alfa_005"]["diferencia"] is not None and h3["p_mcnemar_exacto"] < 0.001
    assert len(r) >= 8 and all("ic95_lo" in c for c in r)


def test_la_integral_por_sistema_y_el_comando_pasan_por_el_guardian_sin_imprimir_identificadores(tmp_path, capsys):
    gold, docs, pred = _datos()
    d = tmp_path / "pred"
    d.mkdir()
    for b, p in pred.items():
        (d / f"{b}.jsonl").write_text("\n".join(json.dumps({"frag_id": i, "prediccion": x}) for i, x in p.items()), encoding="utf-8")
    g = tmp_path / "g.json"
    g.write_text(json.dumps([{"frag_id": i, "doc_id": docs[i], "decision": x} for i, x in gold.items()]), encoding="utf-8")
    pc = tmp_path / "pc.json"
    pc.write_text(json.dumps([{"frag_id": "p1", "doc_id": "x1", "decision": P(("mandato", "operador"))}, {"frag_id": "p2", "doc_id": "x1", "decision": NO}]), encoding="utf-8")
    res = tmp_path / "res.json"
    res.write_text(json.dumps({"seleccion": SEL}), encoding="utf-8")
    assert at.main(["--gold-final", str(g), "--predicciones", str(d), "--resultados", str(res), "--gold-post-corte", str(pc), "--salida", str(tmp_path / "s"), "--n-boot", "50"]) == 0
    assert "d0" not in capsys.readouterr().out
    assert "\tOK\tanalisis_post_eval\t" in Path(guard.RUTA_LOG).read_text(encoding="utf-8")
    salida = json.loads((tmp_path / "s" / "analisis_tutor.json").read_text(encoding="utf-8"))
    assert salida["integral"]["R-gpt"]["aciertos"] == 30 and salida["integral"]["B2"]["aciertos"] == 12 and salida["post_corte"]["n_fragmentos"] == 2
    assert salida["h2"]["hipotesis"] == "H2" and "d0:" not in json.dumps(salida)
