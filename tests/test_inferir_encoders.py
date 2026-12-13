"""Inferencia de los codificadores ya entrenados: modelo diminuto sintético (ningún checkpoint real); verifica huellas, formato de las predicciones y que se niega ante cualquier discrepancia."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.evaluacion import inferir_encoders as ie  # noqa: E402

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "el", "prestador", "deberá", "presentar", "informe", "no", "podrá", "la", "agencia"]


def _checkpoint(carpeta: Path, semilla: int = 0) -> str:
    from torch import nn
    from transformers import BertConfig, BertModel, BertTokenizerFast
    carpeta.mkdir(parents=True)
    (carpeta / "vocab.txt").write_text("\n".join(VOCAB) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(carpeta / "vocab.txt")).save_pretrained(carpeta)
    cfg = BertConfig(vocab_size=len(VOCAB), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64)
    cfg.save_pretrained(carpeta)
    torch.manual_seed(semilla)

    class C(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder, self.drop = BertModel(cfg, add_pooling_layer=False), nn.Dropout(0.1)
            self.cabeza_es, self.cabeza_tipo = nn.Linear(16, 1), nn.Linear(16, 3)

    torch.save({"modelo": C().state_dict(), "epoca": 3}, carpeta / "mejor.pt")
    sumas = [f"{ie.sha256_archivo(p)}  {p.name}" for p in sorted(carpeta.iterdir()) if p.is_file() and p.name != "SHA256SUMS.txt"]
    (carpeta / "SHA256SUMS.txt").write_text("\n".join(sumas) + "\n", encoding="utf-8")
    return ie.sha256_archivo(carpeta / "mejor.pt")


@pytest.fixture
def entorno(tmp_path):
    modelos = tmp_path / "modelos"
    sha = {"beto_s42": _checkpoint(modelos / "beto_s42", 1)}
    filas = [{"frag_id": f"tel-x:{i:03d}", "doc_id": f"d{i % 2}", "texto": "el prestador deberá presentar el informe a la agencia" if i % 2 else "no podrá el prestador presentar el informe", "copia_en_train": i < 2} for i in range(6)]
    val = tmp_path / "val.jsonl"
    val.write_text("\n".join(json.dumps(f) for f in filas) + "\n", encoding="utf-8")
    corridas = tmp_path / "corridas.json"
    corridas.write_text(json.dumps({"datos": {"val_sha256_16": ie.sha256_archivo(val)}, "corridas": [{"corrida": k, "sha256_checkpoint_mejor_pt": v} for k, v in sha.items()]}), encoding="utf-8")
    return {"raiz": tmp_path, "modelos": modelos, "val": val, "corridas": corridas, "filas": filas}


def _correr(e, salida="salida"):
    return ie.correr(e["modelos"], e["val"], e["corridas"], e["raiz"] / salida, modelos=("beto",), semillas=(42,))


def test_la_inferencia_escribe_el_formato_de_los_demas_brazos_sin_metricas(entorno):
    info = _correr(entorno)
    assert info["n_val"] == 6 and info["n_sin_copias"] == 4 and info["checkpoints"]["beto_s42"]["epoca_del_checkpoint"] == 3
    filas = [json.loads(l) for l in (entorno["raiz"] / "salida" / "beto_s42.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [f["frag_id"] for f in filas] == [f["frag_id"] for f in entorno["filas"]] and [f["copia_en_train"] for f in filas] == [True, True, False, False, False, False]
    for f in filas:
        d = f["prediccion"]
        assert d["es_obligacion"] in ("si", "no") and set(d) == {"es_obligacion", "subtipo_no_obligacion", "pares", "evidencia"} and f["costo_usd"] == 0.0
        assert all(p["destinatario"] is None and p["tipo"] in ie.TIPOS for p in d["pares"]) and (d["es_obligacion"] == "no") <= (d["pares"] == [])
        assert 0 <= f["p_es"] <= 1 and len(f["p_tipo"]) == 3
    assert not any("f1" in k.lower() for f in filas for k in f)                              # no calcula métricas
    # determinista: una segunda corrida da lo mismo
    _correr(entorno, "salida2")
    def sin_tiempo(ruta):
        return [{k: v for k, v in json.loads(l).items() if k != "latencia_s"} for l in ruta.read_text(encoding="utf-8").splitlines()]
    assert sin_tiempo(entorno["raiz"] / "salida2" / "beto_s42.jsonl") == sin_tiempo(entorno["raiz"] / "salida" / "beto_s42.jsonl")


def test_la_decision_usa_el_umbral_0_5_y_un_si_sin_tipo_queda_sin_pares():
    d = ie.decision(0.9, [0.7, 0.2, 0.6])
    assert d["es_obligacion"] == "si" and [p["tipo"] for p in d["pares"]] == ["mandato", "habilitacion"]
    assert ie.decision(0.5, [0.1, 0.1, 0.1])["pares"] == [] and ie.decision(0.5, [0.1, 0.1, 0.1])["es_obligacion"] == "si"
    assert ie.decision(0.49, [0.9, 0.9, 0.9]) == {"es_obligacion": "no", "subtipo_no_obligacion": None, "pares": [], "evidencia": ""}


@pytest.mark.parametrize("que", ["checkpoint_alterado", "archivo_faltante", "sha_corrida_distinto", "val_distinto", "falta_sumas"])
def test_se_niega_ante_cualquier_discrepancia_de_integridad_sin_predecir(entorno, que):
    e = entorno
    ck = e["modelos"] / "beto_s42"
    if que == "checkpoint_alterado":
        with open(ck / "mejor.pt", "ab") as f:
            f.write(b"x")
    elif que == "archivo_faltante":
        (ck / "vocab.txt").unlink()
    elif que == "sha_corrida_distinto":
        d = json.loads(e["corridas"].read_text(encoding="utf-8"))
        d["corridas"][0]["sha256_checkpoint_mejor_pt"] = "0" * 64
        e["corridas"].write_text(json.dumps(d), encoding="utf-8")
    elif que == "val_distinto":
        with open(e["val"], "a", encoding="utf-8") as f:
            f.write(json.dumps({"frag_id": "tel-x:999", "doc_id": "d9", "texto": "el informe", "copia_en_train": False}) + "\n")
    else:
        (ck / "SHA256SUMS.txt").unlink()
    with pytest.raises(ie.IntegridadFallida):
        _correr(e)
    assert not (e["raiz"] / "salida" / "beto_s42.jsonl").exists()
    assert ie.main(["--modelos-dir", str(e["modelos"]), "--val", str(e["val"]), "--corridas", str(e["corridas"]), "--salida", str(e["raiz"] / "s3")]) == 2
