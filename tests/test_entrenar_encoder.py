"""Script de entrenamiento de la VM con GPU: pruebas en CPU con un encoder diminuto y datos inventados (no hay red ni modelos reales)."""
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu_vm"))
import entrenar_encoder as ee  # noqa: E402

PALABRAS = ["el", "operador", "deberá", "prohíbe", "podrá", "informar", "servicio", "usuario", "definición", "ámbito", "norma", "se", "no", "reportar", "plazo"]


@pytest.fixture(scope="module")
def modelo_dir(tmp_path_factory):
    from transformers import BertConfig, BertModel, BertTokenizerFast
    d = tmp_path_factory.mktemp("modelo")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + PALABRAS
    (d / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=True)
    tok.save_pretrained(d)
    torch.manual_seed(0)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64)).save_pretrained(d)
    return d


def _registro(i, split, doc):
    palabras = [PALABRAS[(i * 3 + k) % len(PALABRAS)] for k in range(6)]
    texto = " ".join(palabras)
    if "deberá" in palabras:
        es, pares = "si", [{"tipo": "mandato", "destinatario": "operador"}]
    elif "prohíbe" in palabras:
        es, pares = "si", [{"tipo": "prohibicion", "destinatario": None}]
    elif "podrá" in palabras:
        es, pares = "si", [{"tipo": "habilitacion", "destinatario": "usuario_final"}]
    else:
        es, pares = "no", []
    r = {"frag_id": f"{split}-{i:03d}", "doc_id": doc, "split": split, "texto": texto, "es_obligacion": es, "pares": pares}
    if split == "val":
        r["copia_en_train"] = i % 4 == 0
    return r


def _escribir(ruta, registros):
    ruta.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in registros) + "\n", encoding="utf-8")


@pytest.fixture()
def datos(tmp_path):
    train = [_registro(i, "train", f"dt{i % 8}") for i in range(48)]
    val = [_registro(100 + i, "val", f"dv{i % 3}") for i in range(16)]
    _escribir(tmp_path / "train.jsonl", train)
    _escribir(tmp_path / "val.jsonl", val)
    return tmp_path


def _args(modelo_dir, datos, salida, *extra):
    return ["--modelo-dir", str(modelo_dir), "--nombre", "beto", "--train", str(datos / "train.jsonl"), "--val", str(datos / "val.jsonl"), "--salida", str(salida), "--semilla", "42",
            "--epocas", "2", "--lote", "8", "--lote-eval", "8", "--max-len", "16", "--lr", "1e-3", "--cpu", *extra]


def _eventos(salida):
    return [json.loads(l) for l in (Path(salida) / "experimento.jsonl").read_text(encoding="utf-8").splitlines()]


def test_corrida_completa_registra_semilla_commit_versiones_gpu_y_huellas(modelo_dir, datos, tmp_path):
    salida = tmp_path / "corrida"
    assert ee.main(_args(modelo_dir, datos, salida)) == 0
    ev = _eventos(salida)
    ini = ev[0]
    assert ini["evento"] == "inicio" and ini["semilla"] == 42 and "commit" in ini and "manifiesto" in ini["commit"]
    assert {"python", "torch", "transformers", "numpy", "scikit_learn"} <= set(ini["versiones"])
    assert "cuda_disponible" in ini["gpu"] and ini["gpu"]["cuda_disponible"] is False
    assert ini["huellas_datos"]["train"] == hashlib.sha256((datos / "train.jsonl").read_bytes()).hexdigest()
    assert ini["huella_script"] == ee.sha256_archivo(ee.AQUI) and ini["n_train"] == 48 and ini["n_val"] == 16
    assert [e["evento"] for e in ev].count("epoca") == 2 and ev[-1]["evento"] == "fin"
    assert (salida / "COMPLETA").exists() and (salida / "ckpt" / "mejor.pt").exists()
    pred = (salida / "predicciones_val.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(pred) == 16 and {"frag_id", "p_es_obligacion", "p_mandato"} <= set(json.loads(pred[0]))
    m = ev[2]["sin_copias"]
    assert m["n"] == 12 and 0 <= m["f1_es_obligacion"] <= 1       # la cifra principal es validation SIN copias
    assert ee.main(_args(modelo_dir, datos, salida)) == 0          # una corrida completa no se repite
    assert [e["evento"] for e in _eventos(salida)].count("inicio") == 1


@pytest.mark.parametrize("extra", [("--parar-despues-de-epoca", "1"), ("--cada-pasos", "2", "--parar-despues-de-pasos", "3")])
def test_reanudar_da_el_mismo_resultado_que_una_corrida_sin_interrupcion(modelo_dir, datos, tmp_path, extra):
    a, b = tmp_path / "a", tmp_path / "b"
    assert ee.main(_args(modelo_dir, datos, a)) == 0
    assert ee.main(_args(modelo_dir, datos, b, *extra)) == 3                  # se detuvo a medias
    assert not (b / "COMPLETA").exists() and (b / "ckpt" / "ultimo.pt").exists()
    assert ee.main(_args(modelo_dir, datos, b)) == 0                          # el MISMO comando continúa
    assert "reanudacion" in [e["evento"] for e in _eventos(b)]
    pa = [json.loads(l) for l in (a / "predicciones_val.jsonl").read_text(encoding="utf-8").splitlines()]
    pb = [json.loads(l) for l in (b / "predicciones_val.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [x["frag_id"] for x in pa] == [x["frag_id"] for x in pb]
    for x, y in zip(pa, pb):
        assert abs(x["p_es_obligacion"] - y["p_es_obligacion"]) < 1e-5
    ha, hb = json.loads((a / "resumen.json").read_text())["historia"], json.loads((b / "resumen.json").read_text())["historia"]
    assert [round(h["perdida_media"], 5) for h in ha] == [round(h["perdida_media"], 5) for h in hb]


def test_un_checkpoint_de_otra_configuracion_no_se_mezcla(modelo_dir, datos, tmp_path):
    s = tmp_path / "c"
    assert ee.main(_args(modelo_dir, datos, s, "--parar-despues-de-epoca", "1")) == 3
    args = _args(modelo_dir, datos, s)
    args[args.index("--lr") + 1] = "5e-4"
    with pytest.raises(SystemExit):
        ee.main(args)


@pytest.mark.parametrize("cambio,mensaje", [
    (lambda r: r.update(split="test"), "split"),
    (lambda r: r.update(confidencial=True), "confidencial"),
    (lambda r: r.update(gold_ood=True), "confidencial|gold"),
    (lambda r: r.update(es_obligacion="no", pares=[{"tipo": "mandato", "destinatario": None}]), "no lleva pares"),
    (lambda r: r.update(es_obligacion="si", pares=[]), "al menos un par"),
    (lambda r: r.update(pares=[{"tipo": "otro", "destinatario": None}], es_obligacion="si"), "esquema aprobado"),
])
def test_rechaza_datos_fuera_de_las_reglas_antes_de_entrenar(modelo_dir, datos, tmp_path, capsys, cambio, mensaje):
    reg = [json.loads(l) for l in (datos / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    cambio(reg[0])
    _escribir(datos / "train.jsonl", reg)
    salida = tmp_path / "x"
    assert ee.main(_args(modelo_dir, datos, salida)) == 2
    assert re.search(mensaje, capsys.readouterr().err)
    assert not (salida / "experimento.jsonl").exists()


def test_rechaza_documentos_o_fragmentos_compartidos_entre_train_y_val(modelo_dir, datos, tmp_path):
    val = [json.loads(l) for l in (datos / "val.jsonl").read_text(encoding="utf-8").splitlines()]
    val[0]["doc_id"] = "dt1"
    _escribir(datos / "val.jsonl", val)
    assert ee.main(_args(modelo_dir, datos, tmp_path / "y")) == 2


def test_el_manifiesto_se_verifica_antes_de_entrenar(modelo_dir, datos, tmp_path, capsys):
    def manifiesto(h_train):
        m = {"commit": "abc123", "archivos": [{"ruta": "datos/train.jsonl", "sha256": h_train}, {"ruta": "datos/val.jsonl", "sha256": ee.sha256_archivo(datos / "val.jsonl")}]}
        (tmp_path / "MANIFEST_GPU.json").write_text(json.dumps(m), encoding="utf-8")
        return str(tmp_path / "MANIFEST_GPU.json")
    mal = tmp_path / "mal"
    assert ee.main(_args(modelo_dir, datos, mal, "--manifiesto", manifiesto("0" * 64))) == 2
    assert "SHA-256 no coincide" in capsys.readouterr().err and not (mal / "experimento.jsonl").exists()
    bien = tmp_path / "bien"
    assert ee.main(_args(modelo_dir, datos, bien, "--manifiesto", manifiesto(ee.sha256_archivo(datos / "train.jsonl")))) == 0
    assert _eventos(bien)[0]["commit"]["manifiesto"] == "abc123"


def test_el_script_no_lee_env_ni_claves_ni_variables_de_entorno_ni_usa_la_red():
    codigo = ee.AQUI.read_text(encoding="utf-8")
    cuerpo = codigo.split('"""', 2)[2]
    for prohibido in ("dotenv", ".env", "environ", "getenv", "requests", "urllib", "http://", "https://", "socket", "load_dotenv"):
        assert prohibido not in cuerpo, prohibido
    assert "local_files_only=True" in cuerpo and "weights_only=True" in cuerpo and "weights_only=False" not in cuerpo
    assert not any(k in cuerpo for k in ("OPENAI", "ANTHROPIC", "API_KEY"))
