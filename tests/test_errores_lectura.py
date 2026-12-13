"""Archivo de lectura de errores CON texto, fuera del repo, por el guardián con el propósito propio `analisis_errores_texto` (2026-11-22). Todo SINTÉTICO."""
import csv
import hashlib
import json
import random
from pathlib import Path

import pandas as pd
import pytest

from src import guard
from src.evaluacion import errores_lectura as el
from src.evaluacion import evaluacion_final as ef

SI_M = {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": "operador"}]}
SI_P = {"es_obligacion": "si", "pares": [{"tipo": "prohibicion", "destinatario": "operador"}]}
NO = {"es_obligacion": "no", "pares": []}
LLM_NO = {"es_obligacion": "no", "subtipo_no_obligacion": "definicion", "pares": [], "evidencia": ["Se define el término"]}


def _montar(tmp_path, gold, preds):
    e = tmp_path / "e"
    (e / "predicciones").mkdir(parents=True)
    ids = [f"tel-x:{i:03d}" for i in range(len(gold))]
    (e / "gold_final.json").write_text(json.dumps([{"frag_id": i, "doc_id": f"d{k // 5}", "decision": d} for k, (i, d) in enumerate(zip(ids, gold))]), encoding="utf-8")
    for b, ps in preds.items():
        (e / "predicciones" / f"{b}.jsonl").write_text("\n".join(json.dumps({"frag_id": i, "prediccion": p, "costo_usd": 0.0}) for i, p in zip(ids, ps)), encoding="utf-8")
    docs = e / "paquetes" / "paquete_gold_u.uno" / "documentos"
    docs.mkdir(parents=True)
    filas = []
    for k, i in enumerate(ids):
        b = f"Texto sintético número {k}, con coma y\nsalto de línea.".encode("utf-8")
        (docs / f"frag_{k:010x}.txt").write_bytes(b)
        filas.append({"frag_id": i, "nombre_opaco": f"frag_{k:010x}.txt", "sha256": hashlib.sha256(b).hexdigest(), "doc_id": f"d{k // 5}"})
    with open(e / "manifest_gold.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["frag_id", "nombre_opaco", "sha256", "doc_id"])
        w.writeheader()
        w.writerows(filas)
    pd.DataFrame({"doc_id": [f"d{k}" for k in range(len(ids) // 5 + 1)] + ["otro"], "jerarquia": ["resolucion"] * (len(ids) // 5 + 1) + ["acuerdo_ministerial"],
                  "numero": [f"RESOLUCION ARCOTEL- 2025-{k:04d}" for k in range(len(ids) // 5 + 1)] + ["MINTEL-STAP-2025-0001-R"], "texto": "no se lee"}).to_parquet(e / "inventario.parquet")
    return e, ids


def _correr(e, tmp_path, monkeypatch, brazos=("R-gpt", "F-claude"), muestra=None):
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: None)
    return el.correr(e / "gold_final.json", e / "predicciones", e / "manifest_gold.csv", e / "paquetes", e / "inventario.parquet", tmp_path / "privado", list(brazos), muestra)


def _leer(ruta):
    with open(ruta, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_una_fila_por_error_con_texto_etiquetas_justificacion_y_columnas_vacias(tmp_path, monkeypatch):
    gold = [SI_M, SI_M, NO, SI_M]
    r_gpt = [LLM_NO, SI_M, SI_M, SI_P]                 # FN en 0, acierta 1, FP en 2, confusión de tipo en 3
    f_cl = [LLM_NO, SI_M, NO, SI_M]                    # FN en 0 (compartido), el resto acierta
    e, ids = _montar(tmp_path, gold, {"R-gpt": r_gpt, "F-claude": f_cl})
    res = _correr(e, tmp_path, monkeypatch)
    filas = _leer(res["ruta"])
    assert res["filas"] == 4 and res["compartidas"] == 2 and len(filas) == 4
    assert [f["compartido"] for f in filas][:2] == ["sí", "sí"]                      # primero los compartidos
    comp = [f for f in filas if f["compartido"] == "sí"]
    assert {f["brazo"] for f in comp} == {"R-gpt", "F-claude"} and {f["frag_id"] for f in comp} == {ids[0]} and {f["tipo_error"] for f in comp} == {"FN"}
    fp = next(f for f in filas if f["tipo_error"] == "FP")
    ct = next(f for f in filas if f["tipo_error"] == "CT")
    assert fp["frag_id"] == ids[2] and fp["gold_es_obligacion"] == "no" and fp["pred_es_obligacion"] == "si" and fp["pred_tipo"] == "mandato"
    assert ct["frag_id"] == ids[3] and ct["gold_tipo"] == "mandato" and ct["pred_tipo"] == "prohibicion" and ct["gold_destinatario"] == "operador" and ct["compartido"] == "no"
    assert "con coma y\nsalto de línea" in comp[0]["texto"]                           # texto completo, con coma y salto de línea
    assert "subtipo: definicion" in comp[0]["justificacion"] and "evidencia: Se define el término" in comp[0]["justificacion"]
    assert all(f["causa"] == f["gold_discutible"] == f["nota"] == "" for f in filas)
    assert list(filas[0]) == el.CAMPOS


def test_la_norma_sale_del_inventario_con_tipo_de_instrumento_y_numero_limpio(tmp_path, monkeypatch):
    assert el.nombre_de_norma("resolucion", "ARCOTEL- 2026-0086") == "Resolución ARCOTEL-2026-0086"
    assert el.nombre_de_norma("resolucion", "RESOLUCION ARCOTEL-2025-0293") == "Resolución ARCOTEL-2025-0293"
    assert el.nombre_de_norma("resolucion", "01-06SO-ARCOTEL-2024") == "Resolución 01-06SO-ARCOTEL-2024"
    assert el.nombre_de_norma("acuerdo_ministerial", "MINTEL-STAP-2025-0001-R") == "Acuerdo Ministerial MINTEL-STAP-2025-0001-R"
    e, ids = _montar(tmp_path, [SI_M, SI_M, SI_M, SI_M, SI_M, SI_M], {"R-gpt": [NO] * 6, "F-claude": [NO] * 6})
    filas = _leer(_correr(e, tmp_path, monkeypatch)["ruta"])
    assert {f["doc_id"]: f["norma"] for f in filas} == {"d0": "Resolución ARCOTEL-2025-0000", "d1": "Resolución ARCOTEL-2025-0001"}


def test_el_archivo_es_utf8_con_bom_y_coma_y_no_esta_en_el_repo(tmp_path, monkeypatch):
    e, _ = _montar(tmp_path, [SI_M, NO], {"R-gpt": [NO, SI_M], "F-claude": [NO, SI_M]})
    res = _correr(e, tmp_path, monkeypatch)
    b = Path(res["ruta"]).read_bytes()
    assert b.startswith(b"\xef\xbb\xbf") and b.split(b"\r\n")[0].decode("utf-8-sig").startswith("frag_id,doc_id,norma,brazo")
    assert Path(guard.RAIZ).resolve() not in Path(res["ruta"]).resolve().parents


def test_se_niega_a_escribir_dentro_del_repo_antes_de_abrir_nada(tmp_path):
    e, _ = _montar(tmp_path, [SI_M], {"R-gpt": [NO], "F-claude": [NO]})
    llamadas = []
    orig = guard.autorizar_test
    guard.autorizar_test = lambda *a, **k: llamadas.append(a)
    try:
        with pytest.raises(ef.EvaluacionNoAutorizada):
            el.correr(e / "gold_final.json", e / "predicciones", e / "manifest_gold.csv", e / "paquetes", e / "inventario.parquet", Path(guard.RAIZ) / "reports" / "x", ["R-gpt", "F-claude"], None)
    finally:
        guard.autorizar_test = orig
    assert llamadas == []                                                              # se negó antes de pasar por el guardián


def test_pasa_por_el_guardian_una_vez_con_el_proposito_propio_y_gold(tmp_path):
    e, _ = _montar(tmp_path, [SI_M, NO], {"R-gpt": [NO, SI_M], "F-claude": [NO, SI_M]})
    llamadas = []
    orig = guard.autorizar_test
    guard.autorizar_test = lambda *a, **k: llamadas.append((a, k))
    try:
        el.correr(e / "gold_final.json", e / "predicciones", e / "manifest_gold.csv", e / "paquetes", e / "inventario.parquet", tmp_path / "privado", ["R-gpt", "F-claude"], None)
    finally:
        guard.autorizar_test = orig
    assert len(llamadas) == 1 and llamadas[0][0][1] == "analisis_errores_texto" and llamadas[0][1].get("gold") is True


def test_un_texto_con_otra_huella_se_rechaza(tmp_path, monkeypatch):
    e, _ = _montar(tmp_path, [SI_M], {"R-gpt": [NO], "F-claude": [NO]})
    (e / "paquetes" / "paquete_gold_u.uno" / "documentos" / "frag_0000000000.txt").write_text("cambiado", encoding="utf-8")
    with pytest.raises(ef.EvaluacionNoAutorizada):
        _correr(e, tmp_path, monkeypatch)


def test_con_mas_de_40_filas_marca_10_por_brazo_entre_los_no_compartidos_con_la_semilla_42(tmp_path, monkeypatch):
    n = 60
    e, ids = _montar(tmp_path, [SI_M] * n, {"R-gpt": [NO] * n, "F-claude": [NO] * 30 + [SI_M] * 30})   # R-gpt falla los 60; F-claude, los primeros 30 (compartidos)
    res = _correr(e, tmp_path, monkeypatch)
    filas = _leer(res["ruta"])
    assert len(filas) == 90 and res["compartidas"] == 60
    no_comp = [f for f in filas if f["compartido"] == "no"]
    assert len(no_comp) == 30 and all(f["brazo"] == "R-gpt" for f in no_comp)
    marcadas = sorted(f["frag_id"] for f in no_comp if f["muestra"] == "sí")
    assert marcadas == sorted(random.Random(42).sample(sorted(f["frag_id"] for f in no_comp), 10)) and len(marcadas) == 10
    assert all(f["muestra"] == "sí" for f in filas if f["compartido"] == "sí")
    assert res["en_muestra"] == 70


def test_agrega_10_errores_de_e_robertalex_con_su_brazo_sin_justificacion_y_con_la_semilla_42(tmp_path, monkeypatch):
    n = 30
    e, ids = _montar(tmp_path, [SI_M] * n, {"R-gpt": [SI_M] * n, "F-claude": [SI_M] * n, "E-robertalex": [NO] * 20 + [SI_M] * 10})    # E falla los primeros 20
    res = _correr(e, tmp_path, monkeypatch, muestra="E-robertalex")
    filas = _leer(res["ruta"])
    assert res["filas"] == 10 and res["por_brazo"] == {"R-gpt": 0, "F-claude": 0, "E-robertalex": 10} and res["compartidas"] == 0
    assert {f["brazo"] for f in filas} == {"E-robertalex"} and all(f["compartido"] == "no aplica" and f["muestra"] == "sí" and f["justificacion"] == "" for f in filas)
    assert sorted(f["frag_id"] for f in filas) == sorted(random.Random(42).sample(sorted(ids[:20]), 10))
    assert all(f["tipo_error"] == "FN" and f["texto"].startswith("Texto sintético") and f["norma"].startswith("Resolución") for f in filas)


def test_e_robertalex_va_al_final_y_no_cuenta_para_el_umbral_de_40(tmp_path, monkeypatch):
    n = 30
    e, ids = _montar(tmp_path, [SI_M] * n, {"R-gpt": [NO] * 10 + [SI_M] * 20, "F-claude": [NO] * 10 + [SI_M] * 20, "E-robertalex": [NO] * n})
    res = _correr(e, tmp_path, monkeypatch, muestra="E-robertalex")
    filas = _leer(res["ruta"])
    assert res["filas"] == 30 and res["compartidas"] == 20 and res["por_brazo"] == {"R-gpt": 10, "F-claude": 10, "E-robertalex": 10}
    assert [f["brazo"] for f in filas][-10:] == ["E-robertalex"] * 10 and all(f["compartido"] == "sí" for f in filas[:20])
    assert all(f["muestra"] == "sí" for f in filas)                                     # 20 de R-gpt y F-claude: no pasa de 40, todo «sí»


def test_el_comando_no_imprime_texto_ni_etiquetas_y_solo_da_filas_compartidas_por_brazo_y_ruta(tmp_path, monkeypatch, capsys):
    e, _ = _montar(tmp_path, [SI_M, NO, SI_P], {"R-gpt": [NO, SI_M, SI_M], "F-claude": [NO, NO, SI_P], "E-robertalex": [NO, NO, NO]})
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: None)
    rc = el.main(["--gold-final", str(e / "gold_final.json"), "--predicciones", str(e / "predicciones"), "--gold-manifiesto", str(e / "manifest_gold.csv"),
                  "--gold-paquetes", str(e / "paquetes"), "--inventario", str(e / "inventario.parquet"), "--salida", str(tmp_path / "privado")])
    fuera = capsys.readouterr().out
    assert rc == 0 and "Texto sintético" not in fuera and "mandato" not in fuera and "Resolución" not in fuera and "errores_lectura.csv" in fuera
    d = json.loads(fuera)
    assert set(d) == {"filas", "compartidas", "por_brazo", "ruta"} and d["filas"] == sum(d["por_brazo"].values())
