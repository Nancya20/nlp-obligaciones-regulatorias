"""Selección en validation: datos sintéticos (ninguna etiqueta ni predicción real). Reglas registradas del plan + desempate declarado + huella; se fija una sola vez."""
import json
import random
from pathlib import Path

import pytest

from src.evaluacion import evaluacion_final as ef
from src.evaluacion import seleccion_validation as sv


def _datos(n=40, n_docs=5, semilla=1):
    rng = random.Random(semilla)
    ids = [f"v-d{i % n_docs}:{i:03d}" for i in range(n)]
    gold = {i: ef._decision(rng) for i in ids}
    docs = {i: i.split(":")[0] for i in ids}
    return rng, ids, gold, docs


def _ruido(gold, ids, p, rng):
    return {i: (ef._decision(rng) if rng.random() < p else gold[i]) for i in ids}


def test_a_igual_costo_el_desempate_declarado_prefiere_robertalex_y_sin_el_gana_el_orden_alfabetico():
    rng, ids, gold, docs = _datos()
    e = _ruido(gold, ids, 0.05, rng)
    pred = {"E-beto": dict(e), "E-robertalex": dict(e), "Z-gpt": _ruido(gold, ids, 0.4, rng), "Z-claude": _ruido(gold, ids, 0.4, rng), "R-gpt": _ruido(gold, ids, 0.4, rng), "R-claude": _ruido(gold, ids, 0.4, rng)}
    costo = {"E-beto": 0.0, "E-robertalex": 0.0, "Z-gpt": 0.007, "Z-claude": 0.011, "R-gpt": 0.009, "R-claude": 0.013}
    sel, det = sv.seleccionar(gold, docs, pred, costo, n_boot=20)
    assert sel["mejor_E_tipo"] == sel["mejor_E_extraccion"] == "E-robertalex"                       # los dos E empatan con el mismo costo: decide el orden declarado
    sel2, _ = sv.seleccionar(gold, docs, pred, costo, desempate=None, n_boot=20)
    assert sel2["mejor_E_tipo"] == "E-beto"                                                          # sin orden declarado, el alfabético
    assert sel["mejor_R_tipo"] in ("R-gpt", "R-claude") and sel["mejor_R_extraccion"] in ("R-gpt", "R-claude")
    CLAVES = {"mejor_E_tipo", "mejor_E_extraccion", "mejor_E_B2", "mejor_R_tipo", "mejor_R_extraccion", "mejor_R_B2"}
    assert set(sel) == CLAVES and "mejor_modelo" not in sel                                          # sin «mejor modelo» global
    assert sel["mejor_E_B2"] in sv.FAMILIAS["E"] and sel["mejor_R_B2"] in sv.FAMILIAS["R"]
    assert sel["mejor_E_B2"] == "E-robertalex"                                                       # la regla del §4.2 dentro de la familia E, con el mismo desempate
    assert 0 <= det["familias"]["E"]["f1_es_obligacion"]["E-beto"] <= 1


def test_la_seleccion_es_dentro_de_cada_familia_y_f_b1_b2_y_z_no_son_candidatos_aunque_vengan_perfectos():
    rng, ids, gold, docs = _datos()
    pred = {b: dict(gold) for b in ("B1", "B2", "F-gpt", "F-claude", "Z-gpt", "Z-claude")}          # perfectos: si fueran candidatos ganarían
    pred.update({"E-beto": _ruido(gold, ids, 0.1, rng), "E-robertalex": _ruido(gold, ids, 0.1, rng), "Z-gpt": _ruido(gold, ids, 0.4, rng), "Z-claude": _ruido(gold, ids, 0.4, rng),
                 "R-gpt": _ruido(gold, ids, 0.4, rng), "R-claude": _ruido(gold, ids, 0.4, rng)})
    costo = {b: 0.01 for b in pred}
    sel, det = sv.seleccionar(gold, docs, pred, costo, n_boot=20)
    ajenos = {"B1", "B2", "F-gpt", "F-claude", "Z-gpt", "Z-claude"}
    assert not (ajenos & set(sel.values())) and all(not (ajenos & set(f["f1_es_obligacion"])) for f in det["familias"].values())
    assert set(sv.EXCLUIDOS) == ajenos
    # cada familia elige solo entre los suyos: ningún mejor E es un R ni al revés, aunque los R sean mucho mejores que los E
    assert all(sel[k] in sv.FAMILIAS["E"] for k in sel if k.startswith("mejor_E_")) and all(sel[k] in sv.FAMILIAS["R"] for k in sel if k.startswith("mejor_R_"))


def _escribir_entradas(raiz: Path, n=40, n_docs=5, completo_enc=True):
    rng, ids, gold, docs = _datos(n, n_docs)
    banco = raiz / "banco"
    for corto, modelo in sv.LLM.items():
        for brazo in ("Z", "R"):
            base = banco / f"{modelo}_{brazo}"
            base.mkdir(parents=True)
            p = _ruido(gold, ids, 0.35 if corto == "claude" else 0.3, rng)
            (base / "predicciones.jsonl").write_text("\n".join(json.dumps({"frag_id": i, "prediccion": p[i]}) for i in ids), encoding="utf-8")
            (base / "gasto.jsonl").write_text("\n".join(json.dumps({"frag_id": i, "costo_usd": 0.01 if corto == "gpt" else 0.02}) for i in ids), encoding="utf-8")
    enc = raiz / "enc"
    enc.mkdir()
    for modelo in ("beto", "robertalex"):
        for s, ruido in ((42, 0.05), (43, 0.08), (44, 0.06)):
            p = _ruido(gold, ids, ruido, rng)
            lista = ids if completo_enc or s != 42 else ids[:-3]
            (enc / f"{modelo}_s{s}.jsonl").write_text("\n".join(json.dumps({"frag_id": i, "prediccion": p[i]}) for i in lista), encoding="utf-8")
    return banco, enc, (gold, docs)


def test_correr_fija_la_seleccion_con_su_huella_y_el_detalle_aparte(tmp_path):
    banco, enc, ref = _escribir_entradas(tmp_path)
    inf = sv.correr(banco, enc, tmp_path / "sal", referencia=ref, n_boot=20)
    sel = json.loads((tmp_path / "sal" / "seleccion.json").read_text(encoding="utf-8"))
    assert set(sel) == {"mejor_E_tipo", "mejor_E_extraccion", "mejor_E_B2", "mejor_R_tipo", "mejor_R_extraccion", "mejor_R_B2"} and sel == inf["seleccion"]
    assert any("mejor_modelo" in x for x in inf["no_se_selecciona"]) and any("OE6" in x for x in inf["no_se_selecciona"])
    assert (tmp_path / "sal" / "SELECCION_HUELLA.txt").read_text(encoding="utf-8").split()[0] == sv.sha256_archivo(tmp_path / "sal" / "seleccion.json") == inf["seleccion_sha256"]
    assert "débiles" in inf["rotulo"] and inf["n_fragmentos"] == 40 and inf["costo_usd_por_fragmento"]["E-beto"] == 0.0 and inf["costo_usd_por_fragmento"]["Z-claude"] == pytest.approx(0.02)
    d = inf["encoders_descriptivo_3_semillas"]["E-beto"]
    assert d["semillas"] == [42, 43, 44] and "descriptivo" in d["nota"]                                 # la media ± desviación de las 3 semillas es solo descriptiva
    assert "seleccion" in json.loads((tmp_path / "sal" / "seleccion_informe.json").read_text(encoding="utf-8"))
    assert "f1" not in json.dumps(sel).lower()                                                          # seleccion.json solo trae la selección (su huella es la de la orden)


def test_la_seleccion_se_fija_una_sola_vez_y_se_niega_con_entradas_incompletas(tmp_path):
    banco, enc, ref = _escribir_entradas(tmp_path)
    sv.correr(banco, enc, tmp_path / "sal", referencia=ref, n_boot=20)
    with pytest.raises(sv.SeleccionInvalida, match="una sola vez"):
        sv.correr(banco, enc, tmp_path / "sal", referencia=ref, n_boot=20)
    assert sv.main(["--banco", str(banco), "--encoders", str(enc), "--salida", str(tmp_path / "sal")]) == 2
    t2 = tmp_path / "otro"
    t2.mkdir()
    banco2, enc2, ref2 = _escribir_entradas(t2, completo_enc=False)                                      # a E-beto_s42 le faltan fragmentos
    with pytest.raises(sv.SeleccionInvalida, match="todos los fragmentos"):
        sv.correr(banco2, enc2, t2 / "sal", referencia=ref2, n_boot=20)
    assert not (t2 / "sal" / "seleccion.json").exists()
