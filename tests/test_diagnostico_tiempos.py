"""Diagnóstico de tiempos: SINTÉTICO; solo campos numéricos."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("diagnostico_tiempos", Path(__file__).resolve().parents[1] / "tools" / "diagnostico_tiempos.py")
dt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dt)


def test_separa_el_hueco_entre_llamadas_de_la_llamada_unica_larga():
    rs = [{"frag_id": f"f{i}", "modelo": "m", "brazo": "R", "latencia_s": 2.0, "intentos": 1} for i in range(10)]
    reg = [{"t": f"2026-11-20T20:00:{2 * i:02d}", "modelo": "m", "brazo": "R", "frag_id": f"f{i}"} for i in range(5)] + \
          [{"t": f"2026-11-20T21:00:{2 * i:02d}", "modelo": "m", "brazo": "R", "frag_id": f"f{i + 5}"} for i in range(5)]
    r = dt.diagnosticar({"R-x": rs}, reg, {"R-x": 3620.0})["R-x"]
    assert r["llamadas_en_registro"] == 10 and r["huecos_mayores_de_60_s"] == 1 and r["hueco_mas_largo_entre_llamadas_s"] == 3592.0
    assert r["la_mayor_interrupcion_es"] == "tiempo fuera de las llamadas" and r["tiempo_pared_s_por_fragmento_sin_la_mayor_interrupcion"] == 2.8
    rs2 = [dict(x, latencia_s=1000.0 if k == 0 else 2.0) for k, x in enumerate(rs)]
    r2 = dt.diagnosticar({"R-x": rs2}, reg, {"R-x": 1100.0})["R-x"]
    assert r2["llamada_mas_larga_s"] == 1000.0
    r3 = dt.diagnosticar({"R-x": [dict(x, latencia_s=3590.0 if k == 0 else 2.0) for k, x in enumerate(rs)]}, reg, {"R-x": 3620.0})["R-x"]
    assert r3["la_mayor_interrupcion_es"] == "una llamada única"


def test_trae_medianas_de_latencia_y_de_intervalo_entre_llamadas():
    rs = [{"frag_id": f"f{i}", "modelo": "m", "brazo": "R", "latencia_s": v, "intentos": 1} for i, v in enumerate([1.0, 2.0, 3.0, 100.0])]
    reg = [{"t": f"2026-11-20T20:00:{s:02d}", "modelo": "m", "brazo": "R", "frag_id": f"f{i}"} for i, s in enumerate([0, 2, 4, 6])]
    r = dt.diagnosticar({"R-x": rs}, reg, {"R-x": 8.0})["R-x"]
    assert r["latencia_mediana_por_fragmento_s"] == 2.5 and r["latencia_media_por_fragmento_s"] == 26.5 and r["intervalo_mediano_entre_llamadas_s"] == 2.0
