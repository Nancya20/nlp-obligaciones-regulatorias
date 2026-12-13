"""Diagnóstico del camino y del formato del post-corte: solo cifras, sin API, sin comparar con el gold (2026-11-21). Todo SINTÉTICO."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src import guard
from src.evaluacion import diagnostico_camino_postcorte as dc
from src.evaluacion import evaluacion_final as ef

TXT = "El prestador deberá presentar el informe."


def _paquetes(tmp_path, prefijo, textos, nombre_manifiesto):
    docs = tmp_path / "paq" / f"{prefijo}_u.uno" / "documentos"
    docs.mkdir(parents=True, exist_ok=True)
    filas = []
    for i, t in enumerate(textos):
        n = f"frag_{i:010x}.txt"
        b = t.encode("utf-8")
        (docs / n).write_bytes(b)
        filas.append({"frag_id": f"x:{i}", "nombre_opaco": n, "norma": "N", "sha256": hashlib.sha256(b).hexdigest()})
    man = tmp_path / nombre_manifiesto
    with open(man, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["frag_id", "nombre_opaco", "norma", "sha256"])
        w.writeheader()
        w.writerows(filas)
    return man, tmp_path / "paq", [f["frag_id"] for f in filas]


def test_los_lectores_replican_a_los_de_evaluacion_final(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "autorizar_test", lambda *a, **k: None)
    man, paq, ids = _paquetes(tmp_path, "paquete_postcorte", [TXT, "Otro texto."], "m_pc.csv")
    real = ef._leer_textos_post_corte(man, paq)
    mio = dc.leer_como_postcorte(man, paq)
    assert [mio[i].decode("utf-8") for i in real.frag_id] == list(real.texto)
    man2, paq2, ids2 = _paquetes(tmp_path / "g", "paquete_gold", [TXT, "Otro texto."], "m_g.csv")
    import pandas as pd
    pq = tmp_path / "f.parquet"
    pd.DataFrame({"frag_id": ids2, "doc_id": "D", "split": "test", "grupo": 0.0, "confidencial": False, "texto": [None, None]}).to_parquet(pq)
    real2 = ef._leer_textos_de_test(ids2, parquet=pq, manifiesto=man2, paquetes=paq2)
    mio2 = dc.leer_como_principal(man2, paq2, ids2)
    assert [mio2[i].decode("utf-8") for i in real2.frag_id] == list(real2.texto)


def test_un_documento_con_otra_huella_se_rechaza(tmp_path):
    man, paq, ids = _paquetes(tmp_path, "paquete_postcorte", [TXT], "m.csv")
    (paq / "paquete_postcorte_u.uno" / "documentos" / "frag_0000000000.txt").write_text("cambiado", encoding="utf-8")
    with pytest.raises(dc.DiagnosticoInvalido):
        dc.leer_como_postcorte(man, paq)


def test_el_formato_detecta_cada_condicion_y_no_devuelve_texto():
    textos = ["limpio normal.", "Ã±o roto", "&amp; entidad", "escape \\n literal", "duro aqui", "cero​ancho", "línea\r\ncrlf", "# metadatos\ncuerpo", "áéíóú"]
    f = dc.formato(textos, [t.encode("utf-8") for t in textos] + [])
    assert f["n"] == 9 and f["pct_textos_con_mojibake"] == 11.1 and f["pct_textos_con_entidades_html"] == 11.1 and f["pct_textos_con_escapes_literales"] == 11.1
    assert f["pct_textos_con_espacio_duro"] == 11.1 and f["pct_textos_con_ancho_cero"] == 11.1 and f["pct_textos_con_retorno_de_carro"] == 11.1 and f["pct_textos_que_empiezan_con_metadatos"] == 11.1
    assert f["bytes"]["pct_con_crlf"] == 11.1 and f["bytes"]["pct_utf8_valido"] == 100.0
    assert "metadatos" not in json.dumps(f).replace("empiezan_con_metadatos", "")


def test_b1_cuenta_patrones_por_fragmento_y_declara_que_no_hay_condiciones_previas():
    b = dc.coincidencias_b1(["El prestador deberá presentar el informe.", "Texto sin marcadores.", "No podrá instalar y podrá solicitar."])
    assert b["n"] == 3 and sum(b["fragmentos_por_numero_de_patrones"].values()) == 3 and b["fragmentos_por_numero_de_patrones"].get(0) == 1
    assert "ninguna" in b["condiciones_previas"]


class Falso:
    def __init__(self, si):
        self.si = si

    def predecir(self, textos):
        return {b: ["si" if self.si else "no"] * len(textos) for b in dc.LOCALES}


def _guardadas(tmp_path, nombre, n, valor):
    d = tmp_path / nombre
    d.mkdir()
    for b in dc.LOCALES:
        with open(d / f"{b}.jsonl", "w", encoding="utf-8") as fh:
            for i in range(n):
                fh.write(json.dumps({"frag_id": f"x:{i}", "prediccion": {"es_obligacion": valor}}) + "\n")
    return d


def test_el_intercambio_reporta_si_y_acuerdo_con_las_guardadas_del_mismo_conjunto(tmp_path):
    d = _guardadas(tmp_path, "g", 4, "no")
    r = dc.intercambio([TXT] * 4, [f"x:{i}" for i in range(4)], Falso(True), d)
    assert r["B1"] == {"n": 4, "si_ahora": 4, "si_guardadas": 0, "acuerdo_pct": 0.0}
    r = dc.intercambio([TXT] * 4, [f"x:{i}" for i in range(4)], Falso(False), d)
    assert r["E-beto"]["acuerdo_pct"] == 100.0


def test_el_comando_pasa_por_el_guardian_sin_api_y_no_imprime_texto(tmp_path, capsys, monkeypatch):
    import pandas as pd
    monkeypatch.delitem(guard.PROPOSITOS_CERRADOS, "diagnostico_camino_postcorte", raising=False)     # el propósito está cerrado desde el 2026-11-22: aquí se simula abierto
    mg, pg, ids_g = _paquetes(tmp_path / "g", "paquete_gold", [TXT, "Segundo texto sobre el servicio."], "mg.csv")
    mp, pp, ids_p = _paquetes(tmp_path / "p", "paquete_postcorte", ["Tercero."], "mp.csv")
    for nombre, ids in (("pr", ids_g), ("pc", ids_p)):
        d = tmp_path / nombre
        d.mkdir()
        for b in dc.LOCALES:
            with open(d / f"{b}.jsonl", "w", encoding="utf-8") as fh:
                for i in ids:
                    fh.write(json.dumps({"frag_id": i, "prediccion": {"es_obligacion": "no"}}) + "\n")
    pq = tmp_path / "f.parquet"
    pd.DataFrame({"texto": ["a b c"] * 5, "split": ["train"] * 5, "candidato": [True] * 5}).to_parquet(pq)
    monkeypatch.setattr(dc, "PredictorLocal", lambda *a, **k: Falso(False))
    monkeypatch.setattr(dc, "tokenizacion", lambda ts, c: {"n": len(ts)})
    rc = dc.main(["--gold-manifiesto", str(mg), "--gold-paquetes", str(pg), "--pc-manifiesto", str(mp), "--pc-paquetes", str(pp), "--predicciones-principal", str(tmp_path / "pr"), "--predicciones-postcorte", str(tmp_path / "pc"),
                  "--modelos-dir", str(tmp_path), "--corridas", str(tmp_path / "c.json"), "--salida", str(tmp_path / "s"), "--parquet", str(pq)])
    fuera = capsys.readouterr().out
    assert rc == 0 and "prestador" not in fuera and "Segundo texto" not in fuera
    log = Path(guard.RUTA_LOG).read_text(encoding="utf-8")
    assert "\tOK\tdiagnostico_camino_postcorte\t" in log and "\teval_final\t" not in log
    assert (tmp_path / "s" / "diagnostico_camino_postcorte.json").is_file()
