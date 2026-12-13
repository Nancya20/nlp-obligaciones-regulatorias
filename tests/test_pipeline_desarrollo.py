"""Datos sintéticos: conservación de etiquetas y rechazo de fuga de información."""
import json
import hashlib

import pandas as pd
import pytest

from src.annotation.registro_anotaciones import nueva_anotacion, AnotacionInvalida, validar_con_texto
from src.dataset.materializar_dataset import integrar_anotaciones, exportar_split
from src.train.ejecutar_baseline import cargar_desarrollo, verificar_separacion, ejecutar
from src.reproducibility.snapshot import listar_archivos_codigo


def fragmento(fid="f1", split="train", texto="Debe reportar."):
    return {"frag_id": fid, "doc_id": "doc_" + fid, "texto": texto, "split": split,
            "dominio": "telecom", "fecha": pd.Timestamp("2020-01-01")}


def anotacion(fid="f1"):
    return nueva_anotacion(fid, "anotador_prueba", "OBLIGACION", estado="VALIDADO",
                           spans=[{"tipo": "ACCION", "char_start": 5, "char_end": 13}])


def test_roundtrip_etiqueta_spans_y_procedencia(tmp_path):
    df = integrar_anotaciones(pd.DataFrame([fragmento()]), [anotacion()])
    exportar_split(df, tmp_path, "train")
    filas = cargar_desarrollo(tmp_path / "train.jsonl", "train")
    assert filas[0]["spans"] == anotacion()["spans"]
    assert filas[0]["clase_deontica"] == "OBLIGACION"
    assert filas[0]["fuente_etiqueta"] == "HUMANA"


@pytest.mark.parametrize("split", ["test", "gold_ood", "gold_competencia", "piloto"])
def test_no_incorpora_gold_protegido(split):
    with pytest.raises(AnotacionInvalida):
        integrar_anotaciones(pd.DataFrame([fragmento(split=split)]), [anotacion()])


def test_no_escoge_anotador_en_conflicto():
    with pytest.raises(AnotacionInvalida):
        integrar_anotaciones(pd.DataFrame([fragmento()]), [anotacion(), anotacion()])


def test_limites_spans_original():
    with pytest.raises(AnotacionInvalida):
        validar_con_texto(anotacion(), "corto")


def test_sin_etiquetas_no_entrena(tmp_path):
    fila = fragmento()
    fila["fecha"] = "2020-01-01"
    (tmp_path / "train.jsonl").write_text(json.dumps(fila), encoding="utf-8")
    with pytest.raises(ValueError, match="humanas"):
        cargar_desarrollo(tmp_path / "train.jsonl", "train")


@pytest.mark.parametrize("campo", ["doc_id", "frag_id", "texto"])
def test_separacion_desarrollo(campo):
    a, b = fragmento(), fragmento("f2", "val", "Otra norma.")
    b[campo] = a[campo]
    with pytest.raises(ValueError, match="TRAIN/VALIDATION"):
        verificar_separacion([a], [b])


def test_baseline_registra_solo_ids_y_metricas(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    for split, nombre, fila in [("train", "train", fragmento()),
                               ("val", "validation", fragmento("f2", "val", "Debe informar mensualmente."))]:
        etiqueta = anotacion(fila["frag_id"])
        df = integrar_anotaciones(pd.DataFrame([fila]), [etiqueta])
        exportar_split(df, dataset, nombre)
    hashes = {n: hashlib.sha256((dataset / (n + ".jsonl")).read_bytes()).hexdigest() for n in ("train", "validation")}
    (dataset / "MANIFEST.json").write_text(json.dumps({"version": "sintetico", "hashes_export": hashes}), encoding="utf-8")
    exp = ejecutar(dataset, "reglas", n_boot=10, raiz=tmp_path)
    salida = tmp_path / "experiments" / exp["experiment_id"]
    assert (salida / "metricas.csv").exists()
    pred = json.loads((salida / "predicciones.jsonl").read_text())
    assert set(pred) == {"frag_id", "tipo_deontico"}


def test_snapshot_incluye_codigo_anotacion_excluye_datos(tmp_path):
    for nombre in ("src/annotation/registro.py", "annotation/datos.py"):
        ruta = tmp_path / nombre
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_text("# prueba", encoding="utf-8")
    assert [p.as_posix() for p in listar_archivos_codigo(tmp_path)] == ["src/annotation/registro.py"]


@pytest.mark.parametrize("revision", [False, "false", "no", 1, None])
def test_ocr_necesita_booleano_humano(revision):
    from src.guard import RevisionVisualPendiente
    fila = {**fragmento(), "texto_origen": "ocr", "revision_visual_ok": revision}
    with pytest.raises(RevisionVisualPendiente):
        integrar_anotaciones(pd.DataFrame([fila]), [anotacion()])
