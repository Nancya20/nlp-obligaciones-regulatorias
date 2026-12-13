"""Adaptación del entrenamiento a la VM de 3,7 GB de RAM: tokenización previa en disco, lotes desde memmap, aviso de RAM, pico de RAM y una sola corrida a la vez."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu_vm"))
import entrenar_encoder as ee  # noqa: E402

from .test_entrenar_encoder import _args, _eventos, datos, modelo_dir  # noqa: E402,F401  (fixtures)


def test_la_tokenizacion_queda_en_disco_y_los_lotes_salen_del_memmap(modelo_dir, datos, tmp_path):
    from transformers import AutoTokenizer
    salida = tmp_path / "corrida"
    assert ee.main(_args(modelo_dir, datos, salida)) == 0
    carpeta = salida / "tokens" / "train"
    for nombre in ("ids.bin", "offsets.npy", "y_es.npy", "y_tipo.npy", "copia.npy", "frag_ids.txt", "docs.txt", "LISTO.json"):
        assert (carpeta / nombre).is_file(), nombre
    toks = ee.Tokens(carpeta)
    assert isinstance(toks.ids, np.memmap) and len(toks) == 48 and len(toks.frag_ids) == 48
    # el lote leído de disco es idéntico al que daría el tokenizador con relleno
    filas = [json.loads(l) for l in (datos / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    tok = AutoTokenizer.from_pretrained(modelo_dir, local_files_only=True)
    idx = [5, 0, 17, 30]
    esperado = tok([filas[i]["texto"] for i in idx], padding=True, truncation=True, max_length=16, return_tensors="pt")
    b = toks.lote(idx, "cpu")
    assert torch.equal(b["input_ids"], esperado["input_ids"]) and torch.equal(b["attention_mask"], esperado["attention_mask"])
    assert [float(x) for x in b["y_es"]] == [1.0 if filas[i]["es_obligacion"] == "si" else 0.0 for i in idx]


def test_la_tokenizacion_se_reutiliza_al_reanudar_y_se_rehace_si_cambian_los_datos(modelo_dir, datos, tmp_path):
    salida = tmp_path / "c"
    assert ee.main(_args(modelo_dir, datos, salida, "--parar-despues-de-epoca", "1")) == 3
    ids = salida / "tokens" / "train" / "ids.bin"
    m0 = ids.stat().st_mtime_ns
    assert ee.main(_args(modelo_dir, datos, salida)) == 0
    assert ids.stat().st_mtime_ns == m0                       # no se volvió a tokenizar
    clave0 = json.loads((salida / "tokens" / "train" / "LISTO.json").read_text())["clave"]
    # otros datos -> otra clave (la caché no se reutiliza)
    otra = tmp_path / "otra"
    toks = ee.preparar_tokens(datos / "train.jsonl", "train", __import__("transformers").AutoTokenizer.from_pretrained(modelo_dir, local_files_only=True), 8, otra, "x")
    assert json.loads((otra / "LISTO.json").read_text())["clave"] != clave0 and len(toks) == 48


def test_aviso_si_la_ram_disponible_es_menor_que_3_gb(modelo_dir, datos, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ee, "ram_mib", lambda: {"total_mib": 3700, "disponible_mib": 2100, "swap_total_mib": 15360, "swap_libre_mib": 15000})
    salida = tmp_path / "poca"
    assert ee.main(_args(modelo_dir, datos, salida)) == 0
    err = capsys.readouterr().err
    assert "AVISO: RAM disponible 2100 MiB < 3 GB" in err
    ini = _eventos(salida)[0]
    assert ini["ram_inicio"]["aviso"] is True and ini["ram_inicio"]["disponible_mib"] == 2100 and ini["ram_inicio"]["minimo_gb"] == 3.0
    monkeypatch.setattr(ee, "ram_mib", lambda: {"total_mib": 16000, "disponible_mib": 9000, "swap_total_mib": 0, "swap_libre_mib": 0})
    salida2 = tmp_path / "mucha"
    assert ee.main(_args(modelo_dir, datos, salida2)) == 0
    assert "AVISO" not in capsys.readouterr().err and _eventos(salida2)[0]["ram_inicio"]["aviso"] is False


def test_el_pico_de_ram_se_registra_por_epoca_y_al_final(modelo_dir, datos, tmp_path):
    salida = tmp_path / "pico"
    assert ee.main(_args(modelo_dir, datos, salida)) == 0
    ev = _eventos(salida)
    assert "pico_ram_tras_tokenizar_mib" in ev[0]
    epocas = [e for e in ev if e["evento"] == "epoca"]
    resumen = json.loads((salida / "resumen.json").read_text(encoding="utf-8"))
    assert all("pico_ram_mib" in e for e in epocas) and "pico_ram_mib" in resumen and "pico_ram_mib" in ev[-1]
    if ee.pico_ram_mib() is not None:                         # en la VM (Linux) o con psutil: es un entero positivo
        assert isinstance(resumen["pico_ram_mib"], int) and resumen["pico_ram_mib"] > 0


def test_lectura_de_meminfo_y_vmhwm(tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:        3790000 kB\nMemAvailable:    2200000 kB\nSwapTotal:      15728640 kB\nSwapFree:       15000000 kB\n", encoding="utf-8")
    assert ee._leer_kb(str(meminfo), "MemAvailable") == 2200000 and ee._leer_kb(str(meminfo), "Nada") is None and ee._leer_kb(str(tmp_path / "no_existe"), "MemTotal") is None
    monkeypatch.setattr(ee, "_leer_kb", lambda ruta, clave: {"MemTotal": 3790000, "MemAvailable": 2200000, "SwapTotal": 15728640, "SwapFree": 15000000}.get(clave) if ruta.endswith("meminfo") else None)
    d = ee.ram_mib()
    assert d == {"total_mib": 3701, "disponible_mib": 2148, "swap_total_mib": 15360, "swap_libre_mib": 14648}


def test_una_sola_corrida_a_la_vez(modelo_dir, datos, tmp_path, capsys):
    carpeta = tmp_path / "corridas"
    carpeta.mkdir()
    (carpeta / ".entrenando.lock").write_text(f"{os.getppid()}\n", encoding="utf-8")        # el proceso padre sigue vivo
    assert ee.main(_args(modelo_dir, datos, carpeta / "a")) == 2
    assert "ya hay un entrenamiento en curso" in capsys.readouterr().err and not (carpeta / "a" / "experimento.jsonl").exists()
    (carpeta / ".entrenando.lock").write_text("999999999\n", encoding="utf-8")                 # un candado viejo, de un proceso que ya no existe
    assert ee.main(_args(modelo_dir, datos, carpeta / "b")) == 0
    assert not (carpeta / ".entrenando.lock").exists()                                         # se libera al terminar


def test_no_hay_dataloader_ni_carga_completa_del_conjunto():
    cuerpo = ee.AQUI.read_text(encoding="utf-8").split('"""', 2)[2]
    for prohibido in ("DataLoader", "num_workers", "load_dataset", "read_json(", "json.load(open", ".readlines()"):
        assert prohibido not in cuerpo, prohibido
    assert "mmap=True" in cuerpo and "np.memmap" in cuerpo and "TROZO" in cuerpo
