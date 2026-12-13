"""Robustez de H3 frente a la dependencia documental: todo SINTÉTICO; ni gold ni predicciones reales; sin texto."""
import json
from pathlib import Path

import numpy as np

from src import guard
from src.evaluacion import robustez_documental as rd

SI = {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": "operador"}]}
NO = {"es_obligacion": "no", "pares": []}


def _datos(n_docs=10, por_doc=6, ventaja_en_todos=True):
    gold, docs, a, b = {}, {}, {}, {}
    for d in range(n_docs):
        for k in range(por_doc):
            i = f"d{d}:{k}"
            gold[i], docs[i] = SI, f"d{d}"
            a[i] = SI                                                              # A siempre acierta
            b[i] = NO if (k < 4 and (ventaja_en_todos or d == 0)) else SI          # B falla en 4 de 6 (en todos los documentos o solo en el primero)
    return gold, docs, a, b


def test_la_diferencia_es_b_menos_c_sobre_n_y_el_ic_excluye_cero_si_la_ventaja_esta_en_todos_los_documentos():
    r = rd.robustez(*_datos(), n_boot=300)
    assert (r["b"], r["c"]) == (40, 0) and r["n_fragmentos"] == 60 and r["n_documentos"] == 10 and r["diferencia"] == round(40 / 60, 4)
    assert r["ic_excluye_cero"] and r["lectura"] == "H3 es robusta a la dependencia documental" and r["ic95_lo"] > 0


def test_el_ic_incluye_cero_si_la_ventaja_viene_de_un_solo_documento():
    r = rd.robustez(*_datos(ventaja_en_todos=False), n_boot=300)
    assert (r["b"], r["c"]) == (4, 0) and not r["ic_excluye_cero"] and r["lectura"] == "H3 no es robusta a la dependencia documental" and r["ic95_lo"] == 0
    assert r["documentos_n_b_c_ordenados_por_b_menos_c"][0] == [6, 4, 0]


def test_el_remuestreo_es_el_mismo_de_los_demas_intervalos_y_es_reproducible():
    from src.eval.metricas_aprobado import _ic_media
    gold, docs, a, b = _datos(ventaja_en_todos=False)
    r1, r2 = rd.robustez(gold, docs, a, b, n_boot=200), rd.robustez(gold, docs, a, b, n_boot=200)
    assert r1 == r2
    ids = sorted(gold)
    d = np.array([1.0 if (i.startswith("d0:") and i[-1] in "0123") else 0.0 for i in ids])
    _, lo, hi = _ic_media(d, [docs[i] for i in ids], 200, 42)
    assert (r1["ic95_lo"], r1["ic95_hi"]) == (round(float(lo), 4), round(float(hi), 4))


def test_el_comando_pasa_por_el_guardian_y_no_imprime_identificadores(tmp_path, capsys):
    gold, docs, a, b = _datos()
    d = tmp_path / "pred"
    d.mkdir()
    for nombre, p in (("R-gpt", a), ("E-robertalex", b)):
        (d / f"{nombre}.jsonl").write_text("\n".join(json.dumps({"frag_id": i, "prediccion": x}) for i, x in p.items()), encoding="utf-8")
    g = tmp_path / "g.json"
    g.write_text(json.dumps([{"frag_id": i, "doc_id": docs[i], "decision": x} for i, x in gold.items()]), encoding="utf-8")
    assert rd.main(["--gold-final", str(g), "--predicciones", str(d), "--salida", str(tmp_path / "s"), "--n-boot", "100"]) == 0
    pantalla = capsys.readouterr().out
    assert "d0" not in pantalla and "robusta" in pantalla
    assert "\tOK\tanalisis_post_eval\t" in Path(guard.RUTA_LOG).read_text(encoding="utf-8")
