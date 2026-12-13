"""`ejecutar_baseline` con un dataset del esquema aprobado (es_obligacion + pares). Todo SINTÉTICO; solo train y validation."""
from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from src.annotation.registro_anotaciones import nueva_anotacion_aprobada
from src.dataset.materializar_dataset import exportar_split, integrar_anotaciones
from src.train.ejecutar_baseline import _esquema_aprobado, cargar_desarrollo, ejecutar

SI = lambda *pares: ("si", [{"tipo": t, "destinatario": d} for t, d in pares], None)       # noqa: E731
NO = ("no", [], None)
CONSTITUTIVA = ("no", [], "constitutiva")

TRAIN = [("el prestador debera presentar el informe anual", SI(("mandato", "operador"))),
         ("la arcotel debera emitir la resolucion", SI(("mandato", "regulador"))),
         ("se prohibe al prestador el uso de frecuencias", SI(("prohibicion", "operador"))),
         ("el abonado podra solicitar el cambio de plan", SI(("habilitacion", "usuario_final"))),
         ("la arcotel podra suspender el servicio", SI(("habilitacion", "regulador"))),
         ("debera constar el registro en el expediente", SI(("mandato", None))),
         ("se define red como conjunto de equipos", CONSTITUTIVA),
         ("capitulo tercero disposiciones generales", NO)] * 3
VAL = [("el prestador debera remitir el informe mensual", SI(("mandato", "operador"))),
       ("se prohibe al prestador la cesion de frecuencias", SI(("prohibicion", "operador"))),
       ("el abonado podra reclamar el cambio de plan", SI(("habilitacion", "usuario_final"))),
       ("se define antena como equipo de radiacion", CONSTITUTIVA),
       ("capitulo cuarto disposiciones transitorias", NO)]


def _dataset(tmp_path, train=TRAIN, val=VAL):
    d = tmp_path / "dataset"
    d.mkdir()
    for split, nombre, filas in (("train", "train", train), ("val", "validation", val)):
        frag = pd.DataFrame([{"frag_id": f"{split}{i:02d}", "doc_id": f"doc_{split}_{i % 4}", "texto": t + (f" art {i}" if split == "train" else ""), "split": split,
                              "dominio": "telecom", "fecha": pd.Timestamp("2020-01-01")} for i, (t, _) in enumerate(filas)])
        regs = [nueva_anotacion_aprobada(f"{split}{i:02d}", "ana", es, pares=pares, subtipo_no_obligacion=sub, estado="VALIDADO")
                for i, (_, (es, pares, sub)) in enumerate(filas)]
        exportar_split(integrar_anotaciones(frag, regs), d, nombre)
    hashes = {n: hashlib.sha256((d / (n + ".jsonl")).read_bytes()).hexdigest() for n in ("train", "validation")}
    (d / "MANIFEST.json").write_text(json.dumps({"version": "sintetico", "hashes_export": hashes}), encoding="utf-8")
    return d


@pytest.mark.parametrize("modelo", ["reglas", "logreg", "svm"])
def test_el_baseline_aprobado_escribe_una_tabla_por_eje_y_la_tasa_sin_prediccion_aparte(tmp_path, modelo):
    exp = ejecutar(_dataset(tmp_path), modelo, n_boot=20, raiz=tmp_path)
    salida = tmp_path / "experiments" / exp["experiment_id"]
    for nombre in ("metricas_es_obligacion", "metricas_tipo", "metricas_destinatario", "similitud_destinatario"):
        assert (salida / f"{nombre}.csv").exists(), nombre
    es = pd.read_csv(salida / "metricas_es_obligacion.csv")
    assert {"si", "no", "macro-F1", "micro-F1"} <= set(es.clase) and set(es.dominio) == {"telecom"}
    dest = pd.read_csv(salida / "metricas_destinatario.csv")
    assert {"operador", "regulador", "usuario_final", "vacio", "macro-F1"} <= set(dest.clase) and not dest[dest.clase == "vacio"].en_macro.iloc[0]
    sim = pd.read_csv(salida / "similitud_destinatario.csv")
    assert set(sim.metrica) == {"jaccard", "masi"} and set(sim.conjunto) == {"destinatarios", "pares"}
    sp = json.loads((salida / "sin_prediccion.json").read_text())
    assert sp["telecom"]["n_fragmentos"] == len(VAL) and sp["telecom"]["tasa_sin_prediccion"] == 0
    pred = [json.loads(l) for l in (salida / "predicciones.jsonl").read_text().splitlines()]
    assert len(pred) == len(VAL) and all(set(p) == {"frag_id", "es_obligacion", "pares"} for p in pred)
    assert (salida / "modelo.joblib").exists() == (modelo != "reglas")
    assert "metricas.csv" not in {p.name for p in salida.iterdir()}                                   # no mezcla con la salida del esquema antiguo
    assert any("tasa_sin_prediccion" in p.read_text(encoding="utf-8") for p in salida.glob("*.json"))   # también queda en los metadatos del experimento


def test_tfidf_aprobado_en_un_caso_separable_acierta_es_obligacion(tmp_path):
    exp = ejecutar(_dataset(tmp_path), "svm", n_boot=20, raiz=tmp_path)
    es = pd.read_csv(tmp_path / "experiments" / exp["experiment_id"] / "metricas_es_obligacion.csv")
    assert es[es.clase == "si"].f1.iloc[0] == pytest.approx(1.0)


def test_cargar_desarrollo_valida_la_decision_aprobada(tmp_path):
    d = _dataset(tmp_path)
    assert len(cargar_desarrollo(d / "validation.jsonl", "val")) == len(VAL)
    malo = [json.loads(l) for l in (d / "validation.jsonl").read_text().splitlines()]
    malo[0]["pares"] = []                                                       # «si» sin pares: inválido
    (d / "val_malo.jsonl").write_text("".join(json.dumps(r) + "\n" for r in malo), encoding="utf-8")
    with pytest.raises(Exception):
        cargar_desarrollo(d / "val_malo.jsonl", "val")


def test_no_se_mezclan_los_dos_esquemas():
    con = {"es_obligacion": "no"}
    sin = {"es_obligacion": None}
    assert _esquema_aprobado({"train": [con], "val": [con]}) is True and _esquema_aprobado({"train": [sin], "val": [sin]}) is False
    with pytest.raises(ValueError, match="mezcla"):
        _esquema_aprobado({"train": [con], "val": [sin]})
