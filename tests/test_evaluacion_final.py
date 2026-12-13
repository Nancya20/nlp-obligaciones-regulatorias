"""Evaluación final (puerta 3): el comando único se prueba SOLO con datos sintéticos y brazos de API en modo simulado; ninguna prueba abre test, gold ni claves."""
import json
import random
import re
from pathlib import Path

import pytest

from src import guard
from src.banco.config import cargar
from src.evaluacion import evaluacion_final as ef


def test_el_modo_sintetico_corre_de_punta_a_punta_con_los_diez_brazos_y_los_conjuntos_aparte(tmp_path, monkeypatch):
    def prohibido(*a, **k):
        raise AssertionError("el modo sintético no debe pasar por el guardián de accesos")
    monkeypatch.setattr(guard, "autorizar_test", prohibido)
    rc = ef.main(["--sintetico", "--salida", str(tmp_path / "s"), "--n", "60", "--n-boot", "50"])
    assert rc == 0
    res = json.loads((tmp_path / "s" / "resultados_finales.json").read_text(encoding="utf-8"))
    assert set(res["brazos"]) == set(ef.BRAZOS) and res["modo"].startswith("SINTETICO") and res["n_fragmentos"] == 60
    assert all(res["brazos"][b]["costo_usd"] > 0 for b in ("Z-gpt", "F-gpt", "R-gpt", "Z-claude", "F-claude", "R-claude"))   # los brazos de API se corrieron (simulados) y traen costo
    assert res["brazos"]["B1"]["costo_usd"] == 0
    for b, r in res["brazos"].items():
        assert r["sin_prediccion"]["n_fragmentos"] == 60 and 0 <= r["f1_es_obligacion"] <= 1
        clases = {x["clase"] for x in r["es_obligacion"]}
        assert {"macro-F1", "micro-F1"} <= clases and all("soporte" in x for x in r["es_obligacion"])      # por categoría, macro y micro, con soporte
        assert r["destinatario"] is not None and r["tipo"] is not None
    assert {"H1", "H2", "H3"} <= {c["hipotesis"] for c in res["contrastes"]} and all(0 <= c["p_holm"] <= 1 for c in res["contrastes"])
    # los conjuntos aparte tienen su PROPIO gold: no son un subconjunto de la principal; sin contrastes
    assert set(res["conjuntos_aparte"]) == {"post_corte", "piloto"}
    assert res["conjuntos_aparte"]["post_corte"]["n_fragmentos"] == 31 and res["conjuntos_aparte"]["piloto"]["n_fragmentos"] == 62
    assert "nunca se suma" in res["conjuntos_aparte"]["post_corte"]["nota"] and "v2.1" in res["conjuntos_aparte"]["piloto"]["nota"]
    assert all("contrastes" not in c for c in res["conjuntos_aparte"].values())
    man = json.loads((tmp_path / "s" / "MANIFEST_resultados.json").read_text(encoding="utf-8"))
    assert set(man) == set(ef.SALIDAS) and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in man.values())
    assert (tmp_path / "s" / "resumen_brazos.csv").read_text(encoding="utf-8").count("\n") == 11
    assert (tmp_path / "s" / "resumen_conjuntos_aparte.csv").read_text(encoding="utf-8").count("\n") == 21     # 2 conjuntos x 10 brazos + encabezado


def test_un_conjunto_aparte_que_comparte_fragmentos_con_la_principal_se_rechaza():
    rng = random.Random(3)
    gold = {f"d{i % 3}:{i}": ef._decision(rng) for i in range(12)}
    docs = {i: i.split(":")[0] for i in gold}
    pred = {"B2": dict(gold)}
    solapado = {"post_corte": {"gold": {"d0:0": gold["d0:0"]}, "docs": {"d0:0": "d0"}, "predicciones": {"B2": {"d0:0": gold["d0:0"]}}}}
    with pytest.raises(ValueError, match="comparte fragmentos"):
        ef.evaluar(gold, docs, pred, {}, {}, solapado, n_boot=10)
    with pytest.raises(ValueError, match="desconocido"):
        ef.evaluar(gold, docs, pred, {}, {}, {"otro": {"gold": {}, "docs": {}, "predicciones": {}}}, n_boot=10)


def _entradas_reales(tmp_path: Path, con_aparte: bool = False, completo: bool = True):
    cfg = cargar("v1")
    gold, docs, pred, costos = ef.conjunto_sintetico(5, 40, 6, cfg, tmp_path, "t")
    gv, dv, pv, cv = ef.conjunto_sintetico(6, 40, 6, cfg, tmp_path, "v")
    sel = ef.seleccion_en_validation(gv, dv, pv, cv, 30, 42)
    e = tmp_path / "entrada"
    (e / "predicciones").mkdir(parents=True)

    def escribir_conjunto(carpeta, gold_, docs_, pred_, costos_, archivo):
        (carpeta).mkdir(parents=True, exist_ok=True)
        (e / archivo).write_text(json.dumps([{"frag_id": i, "doc_id": docs_[i], "decision": gold_[i]} for i in sorted(gold_)]), encoding="utf-8")
        for b, p in pred_.items():
            (carpeta / f"{b}.jsonl").write_text("\n".join(json.dumps({"frag_id": i, "prediccion": v, "costo_usd": costos_.get(b, 0.0) / len(p)}) for i, v in p.items()), encoding="utf-8")

    escribir_conjunto(e / "predicciones", gold, docs, pred, costos, "gold_final.json")
    (e / "informe_integracion.json").write_text(json.dumps({"completo": completo}), encoding="utf-8")
    (e / "seleccion.json").write_text(json.dumps(sel), encoding="utf-8")
    if con_aparte:
        g2, d2, p2, c2 = ef.conjunto_sintetico(7, 12, 3, cfg, tmp_path, "pc")
        escribir_conjunto(e / "pred_pc", g2, d2, p2, c2, "gold_post_corte.json")
    return e


def _orden(e: Path, **cambios):
    o = {"puerta": 3, "frase": ef.FRASE_ORDEN, "autorizada_por": "la investigadora", "fecha": "2026-11-19",
         "gold_final_sha256": ef.sha256_bytes((e / "gold_final.json").read_bytes()), "seleccion_sha256": ef.sha256_bytes((e / "seleccion.json").read_bytes())}
    if (e / "gold_post_corte.json").exists():
        o["post_corte_gold_sha256"] = ef.sha256_bytes((e / "gold_post_corte.json").read_bytes())
    o.update(cambios)
    (e / "orden.json").write_text(json.dumps(o), encoding="utf-8")
    return e / "orden.json"


def _args(e, salida, aparte=False):
    a = ["--real", "--salida", str(salida), "--gold-final", str(e / "gold_final.json"), "--predicciones", str(e / "predicciones"), "--seleccion", str(e / "seleccion.json"),
         "--orden", str(e / "orden.json"), "--n-boot", "30"]
    if aparte:
        a += ["--post-corte-gold", str(e / "gold_post_corte.json"), "--post-corte-predicciones", str(e / "pred_pc")]
    return a


@pytest.mark.parametrize("cambio", [{"frase": "autorizo"}, {"puerta": 2}, {"autorizada_por": ""}, {"fecha": ""}, {"gold_final_sha256": "0" * 64}, {"seleccion_sha256": "f" * 64}])
def test_el_modo_real_se_niega_sin_orden_valida_antes_de_tocar_el_guardian(tmp_path, monkeypatch, cambio):
    e = _entradas_reales(tmp_path)
    _orden(e, **cambio)
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no debe llegar al guardián")))
    assert ef.main(_args(e, tmp_path / "salida")) == 2
    assert not (tmp_path / "salida").exists()


def test_el_modo_real_sin_archivo_de_orden_o_sin_argumentos_se_niega(tmp_path):
    assert ef.main(["--real", "--salida", str(tmp_path / "x")]) == 2
    e = _entradas_reales(tmp_path)
    assert ef.main(_args(e, tmp_path / "salida")) == 2          # no existe orden.json


def test_el_modo_real_con_orden_registra_un_acceso_eval_final_y_solo_corre_una_vez(tmp_path, monkeypatch):
    e = _entradas_reales(tmp_path, con_aparte=True)
    _orden(e)
    llamadas = []
    monkeypatch.setattr(guard, "autorizar_test", lambda desc, proposito: llamadas.append(proposito))
    assert ef.main(_args(e, tmp_path / "salida", aparte=True)) == 0
    assert llamadas == ["eval_final"]
    res = json.loads((tmp_path / "salida" / "resultados_finales.json").read_text(encoding="utf-8"))
    assert res["modo"].startswith("REAL") and res["n_fragmentos"] == 40 and res["brazos_ausentes"] == []
    assert res["conjuntos_aparte"]["post_corte"]["n_fragmentos"] == 12                                      # su propio gold, aparte de los 40 de la principal
    assert ef.main(_args(e, tmp_path / "salida", aparte=True)) == 2           # la evaluación final se corre una sola vez
    assert llamadas == ["eval_final"]


def test_un_gold_aparte_sin_huella_en_la_orden_se_niega(tmp_path, monkeypatch):
    e = _entradas_reales(tmp_path, con_aparte=True)
    _orden(e, post_corte_gold_sha256="1" * 64)
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no debe llegar al guardián")))
    assert ef.main(_args(e, tmp_path / "salida", aparte=True)) == 2
    assert not (tmp_path / "salida").exists()


def test_preparar_orden_calcula_las_huellas_deja_la_firma_vacia_y_se_niega_si_el_gold_no_esta_completo(tmp_path, monkeypatch):
    e = _entradas_reales(tmp_path, con_aparte=True)
    rc = ef.main(["--preparar-orden", "--salida", str(tmp_path / "o"), "--gold-final", str(e / "gold_final.json"), "--seleccion", str(e / "seleccion.json"), "--post-corte-gold", str(e / "gold_post_corte.json")])
    assert rc == 0
    o = json.loads((tmp_path / "o" / "orden_puerta_3.json").read_text(encoding="utf-8"))
    assert o["puerta"] == 3 and o["frase"] == ef.FRASE_ORDEN and o["autorizada_por"] == "" and o["fecha"] == ""
    assert o["gold_final_sha256"] == ef.sha256_bytes((e / "gold_final.json").read_bytes()) and o["seleccion_sha256"] == ef.sha256_bytes((e / "seleccion.json").read_bytes())
    assert o["post_corte_gold_sha256"] == ef.sha256_bytes((e / "gold_post_corte.json").read_bytes()) and "piloto_gold_sha256" not in o
    assert ef.FRASE_ORDEN in (tmp_path / "o" / "ORDEN_PUERTA_3.md").read_text(encoding="utf-8")
    # sin firmar no sirve: el comando real la rechaza
    (e / "orden.json").write_text(json.dumps(o), encoding="utf-8")
    assert ef.main(_args(e, tmp_path / "salida", aparte=True)) == 2
    # firmada, sí
    o.update(autorizada_por="la investigadora", fecha="2026-11-19")
    (e / "orden.json").write_text(json.dumps(o), encoding="utf-8")
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: None)
    assert ef.main(_args(e, tmp_path / "salida", aparte=True)) == 0
    # gold incompleto o provisional: no se prepara orden
    e2 = _entradas_reales(tmp_path / "otro", completo=False)
    assert ef.main(["--preparar-orden", "--salida", str(tmp_path / "o2"), "--gold-final", str(e2 / "gold_final.json"), "--seleccion", str(e2 / "seleccion.json")]) == 2
    assert not (tmp_path / "o2").exists()


def test_un_fragmento_sin_prediccion_cuenta_como_error_y_se_reporta_aparte():
    rng = random.Random(1)
    gold = {f"d{i % 5}:{i}": ef._decision(rng) for i in range(50)}
    docs = {i: i.split(":")[0] for i in gold}
    perfecta = dict(gold)
    mala = {i: (ef.SIN_PREDICCION if k % 2 else gold[i]) for k, i in enumerate(sorted(gold))}
    res = ef.evaluar(gold, docs, {"B2": perfecta, "B1": mala}, {}, {}, None, n_boot=20)
    assert res["brazos"]["B2"]["f1_es_obligacion"] == 1.0 and res["brazos"]["B1"]["f1_es_obligacion"] < 1.0
    assert res["brazos"]["B1"]["sin_prediccion"]["tasa_sin_prediccion"] == 0.5 and res["brazos"]["B2"]["sin_prediccion"]["tasa_sin_prediccion"] == 0.0
