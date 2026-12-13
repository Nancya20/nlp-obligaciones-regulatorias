"""Diagnóstico de normalización del post-corte: solo cifras, por el propósito `diagnostico_postcorte_texto` (2026-11-21). Todo SINTÉTICO."""
import csv
import hashlib
import json
import unicodedata
from pathlib import Path

import pandas as pd
import pytest

from src import guard
from src.evaluacion import diagnostico_normalizacion as dn

NFC = "El prestador deberá presentar el informe."
NFD = unicodedata.normalize("NFD", NFC)


def fake_b1(t):                                                   # reconoce el marcador solo en forma compuesta (NFC)
    return {"es_obligacion": "si" if "deberá" in t else "no"}


def test_las_estadisticas_distinguen_nfc_de_nfd_y_cuentan_caracteres_raros():
    textos = [NFC, NFD, "TEXTO TODO EN MAYUSCULAS CON​RARO", "con�sustitucion", "otra\r\nlinea"]
    e = dn.estadisticas(textos)
    assert e["n"] == 5 and e["ya_en_nfc"] == 4 and e["ya_en_nfd"] == 4 and e["con_marcas_combinantes"] == 1 and e["total_marcas_combinantes"] == 1
    assert e["textos_casi_todo_en_mayusculas"] == 1
    r = e["caracteres_raros"]
    assert r["espacio_no_separable"] == 1 and r["formato"] == 1 and r["sustitucion_fffd"] == 1 and r["retorno_de_carro"] == 1
    assert "prestador" not in json.dumps(e)                       # nunca texto


def test_b1_con_y_sin_nfc():
    b = dn.marcadores_b1([NFC, NFD, NFD], fake_b1)
    assert b == {"n": 3, "si_con_el_texto_tal_cual": 1, "si_con_nfc": 3, "si_con_nfd": 0, "textos_que_cambian_al_pasar_a_nfc": 2}


def _lote(tmp_path, texto=NFD):
    paq = tmp_path / "paq" / "paquete_postcorte_u.uno" / "documentos"
    paq.mkdir(parents=True)
    (paq / "frag_0000000001.txt").write_bytes(texto.encode("utf-8"))
    man = tmp_path / "m.csv"
    with open(man, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["frag_id", "nombre_opaco", "sha256"])
        w.writeheader()
        w.writerow({"frag_id": "x:0", "nombre_opaco": "frag_0000000001.txt", "sha256": hashlib.sha256(texto.encode("utf-8")).hexdigest()})
    return man, tmp_path / "paq"


def test_la_lectura_pasa_por_el_guardian_y_verifica_el_sha256(tmp_path, monkeypatch):
    monkeypatch.delitem(guard.PROPOSITOS_CERRADOS, "diagnostico_postcorte_texto", raising=False)      # el propósito está cerrado desde el 2026-11-22: aquí se simula abierto
    man, paq = _lote(tmp_path)
    assert dn.leer_textos_postcorte(man, paq) == [NFD]
    log = Path(guard.RUTA_LOG).read_text(encoding="utf-8")
    assert "\tOK\tdiagnostico_postcorte_texto\t" in log and "\teval_final\t" not in log
    (paq / "paquete_postcorte_u.uno" / "documentos" / "frag_0000000001.txt").write_text("cambiado", encoding="utf-8")
    with pytest.raises(dn.DiagnosticoInvalido):
        dn.leer_textos_postcorte(man, paq)


def test_la_referencia_solo_lee_entrenamiento(tmp_path):
    p = tmp_path / "f.parquet"
    pd.DataFrame({"texto": ["a1", "b2", "c3", "d4"], "split": ["train", "train", "validation", "test"], "candidato": [True, True, True, True]}).to_parquet(p)
    m = dn.muestra_entrenamiento(p, n=10)
    assert sorted(m) == ["a1", "b2"]


def test_el_comando_no_imprime_texto(tmp_path, capsys, monkeypatch):
    monkeypatch.delitem(guard.PROPOSITOS_CERRADOS, "diagnostico_postcorte_texto", raising=False)      # cerrado desde el 2026-11-22: aquí se simula abierto
    man, paq = _lote(tmp_path)
    p = tmp_path / "f.parquet"
    pd.DataFrame({"texto": [NFC] * 5, "split": ["train"] * 5, "candidato": [True] * 5}).to_parquet(p)
    monkeypatch.setattr(dn, "marcadores_b1", lambda ts, clasificar=None: {"n": len(ts)})
    rc = dn.main(["--manifiesto", str(man), "--paquetes", str(paq), "--salida", str(tmp_path / "s"), "--parquet", str(p), "--n-train", "3"])
    fuera = capsys.readouterr().out
    assert rc == 0 and "prestador" not in fuera and "informe" not in fuera
    assert (tmp_path / "s" / "diagnostico_normalizacion_postcorte.json").is_file()
