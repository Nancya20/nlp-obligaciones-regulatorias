import json

import pytest
import requests

from src.scraping.arcotel import (Bloqueado, Cliente, anio_de, clasificar, clave_url, construir_candidatos,
                                  nombre_local, numero_de, subtipo_de)

CFG = {"base_url": "https://sitio.test", "user_agent": "nlp-regulatorio-tesis/0.1 (+prueba)", "retardo_s": 0.1,
       "timeout_s": 5, "max_reintentos": 2, "max_bloqueos_seguidos": 3}


class Resp:
    def __init__(self, status=200, text="", headers=None):
        self.status_code, self.text, self.headers, self.content = status, text, headers or {}, b""


def _cliente(tmp_path, dormidos=None, permitir_todo=True):
    t = [0.0]
    dormidos = dormidos if dormidos is not None else []

    def dormir(s):
        dormidos.append(s)
        t[0] += s
    cli = Cliente(CFG, tmp_path / "log.jsonl", dormir=dormir, reloj=lambda: t[0])
    if permitir_todo:
        import urllib.robotparser
        cli.rp = urllib.robotparser.RobotFileParser()
        cli.rp.allow_all = True
    return cli


def _eventos(tmp_path):
    return [json.loads(l)["evento"] for l in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]


def test_clasificacion_y_numero():
    assert clasificar("RESOLUCIÓN 01-01SO-ARCOTEL-2026", "https://x/a.pdf") == "directorio"
    assert numero_de("RESOLUCIÓN 01-01SO-ARCOTEL-2026", "") == "01-01SO-ARCOTEL-2026"
    assert clasificar("ARCOTEL-CZO6-2024-0107-itmegagitel", "https://x/a.pdf") == "acto_individual"
    assert clasificar("extracto_de_resolución_no._arcotel-cthb-ctds-2026-0250", "https://x/a.pdf") == "acto_individual"
    assert clasificar("extracto_de_resolución_no._arcotel-2026-0221", "https://x/a.pdf") == "resolucion_arcotel"
    assert clasificar("resolucion_-_alex_vinicio_flores_abarca-signed", "https://x/a.pdf") == "otros"
    assert clasificar("Resolucion No ARCOTEL-2026-0086", "https://x/a.pdf") == "resolucion_arcotel"
    assert numero_de("Resolucion No ARCOTEL-2026-0086", "") == "ARCOTEL-2026-0086"
    assert clasificar("catastro regulatorio", "https://x/catastro.pdf") == "otros"


def test_anio_y_nombres_de_archivo():
    assert anio_de("RESOLUCIÓN 01-01SO-ARCOTEL-2026", "https://x/2018/12/a.pdf", "2026-02-01", [2025, 2026]) == 2026
    assert anio_de("Acta sin año", "https://x/a.pdf", "2025-07-09", [2025, 2026]) == 2025
    # caso real: resolución del Directorio de 2023 subida al sitio en 2025 -> NO es de 2025
    assert anio_de("RESOLUCIÓN 07-01-ARCOTEL-2023", "https://x/RESOLUCION-07-01-ARCOTEL-2023.pdf", "2025-02-01", [2025, 2026]) == 2023
    assert nombre_local("https://x/wp-content/uploads/RESOLUCIO%CC%81N-01.pdf").endswith(".pdf")
    assert clave_url("http://www.Sitio.test/a%20b.pdf") == clave_url("https://sitio.test/a b.pdf")


def test_el_retardo_nunca_baja_de_2_segundos(tmp_path):
    dormidos = []
    cli = _cliente(tmp_path, dormidos)
    assert cli.delay == 2.0
    cli._esperar()
    cli._esperar()
    assert sum(dormidos) >= 2.0          # la segunda espera cubre el piso de 2 s


def test_url_vedada_por_robots_no_se_pide(tmp_path, monkeypatch):
    import urllib.robotparser
    cli = _cliente(tmp_path, permitir_todo=False)
    cli.rp = urllib.robotparser.RobotFileParser()
    cli.rp.parse(["User-agent: *", "Disallow: /privado/"])
    llamadas = []
    monkeypatch.setattr(requests.Session, "get", lambda self, *a, **k: llamadas.append(a) or Resp())
    assert cli.get("https://sitio.test/privado/x.pdf") is None
    assert llamadas == [] and "robots_veda" in _eventos(tmp_path)


def test_sin_robots_no_se_rastrea(tmp_path, monkeypatch):
    cli = _cliente(tmp_path, permitir_todo=False)

    def falla(self, *a, **k):
        raise requests.ConnectionError("sin red")
    monkeypatch.setattr(requests.Session, "get", falla)
    with pytest.raises(Bloqueado):
        cli.cargar_robots()


def test_un_bloqueo_no_se_reintenta_y_tras_tres_se_detiene(tmp_path, monkeypatch):
    cli = _cliente(tmp_path)
    llamadas = []
    monkeypatch.setattr(requests.Session, "get", lambda self, *a, **k: llamadas.append(1) or Resp(429))
    assert cli.get("https://sitio.test/a.pdf") is None
    assert cli.get("https://sitio.test/b.pdf") is None
    with pytest.raises(Bloqueado):
        cli.get("https://sitio.test/c.pdf")
    assert len(llamadas) == 3            # ningún reintento: no se fuerza el acceso


def test_error_de_red_se_reintenta_con_espera_y_sigue(tmp_path, monkeypatch):
    dormidos = []
    cli = _cliente(tmp_path, dormidos)
    estado = {"n": 0}

    def get(self, *a, **k):
        estado["n"] += 1
        if estado["n"] == 1:
            raise requests.ConnectionError("DNS")
        return Resp(200, "ok")
    monkeypatch.setattr(requests.Session, "get", get)
    r = cli.get("https://sitio.test/a.pdf")
    assert r is not None and r.status_code == 200 and estado["n"] == 2
    assert "error_red" in _eventos(tmp_path) and max(dormidos) >= 5


def test_candidatos_unen_fuentes_filtran_anio_y_excluyen_zonales():
    media = [
        {"id": 1, "date": "2026-05-03T10:00:00", "title": {"rendered": "RESOLUCIÓN 02-03SO-ARCOTEL-2026"}, "source_url": "https://s.test/2026/05/a.pdf", "slug": "a"},
        {"id": 2, "date": "2025-01-07T10:00:00", "title": {"rendered": "ARCOTEL-CZO6-2024-0107"}, "source_url": "https://s.test/2025/01/z.pdf", "slug": "z"},
        {"id": 3, "date": "2025-03-01T10:00:00", "title": {"rendered": "Resolución ARCOTEL-2025-0012"}, "source_url": "https://s.test/2025/03/r.pdf", "slug": "r"},
        {"id": 4, "date": "2025-03-01T10:00:00", "title": {"rendered": "Informe de gestión"}, "source_url": "https://s.test/2025/03/i.pdf", "slug": "i"},
    ]
    directorio = [{"titulo": "RESOLUCIÓN 02-03SO-ARCOTEL-2026", "url": "http://s.test/2026/05/a.pdf", "fecha_sitio": None}]
    c = construir_candidatos(directorio, media, [2025, 2026], {"directorio", "resolucion_arcotel"})
    assert [x["clase"] for x in c] == ["resolucion_arcotel", "directorio"]      # ordenado por año y clase
    assert {x["url"].split("/")[-1] for x in c} == {"a.pdf", "r.pdf"}
    assert next(x for x in c if x["clase"] == "directorio")["fuente"] == "directorio+media_wp"


def test_subtipo_separa_lo_administrativo_de_lo_general():
    assert subtipo_de("RESOLUCIÓN ARCOTEL-2025-0004: «PRIMERA REFORMA AL PLAN OPERATIVO ANUAL POA 2025»", "resolucion_arcotel") == "administrativa_interna"
    assert subtipo_de("RESOLUCIÓN ARCOTEL-2025-0024: «RADIO RUMBA MANABITA»", "resolucion_arcotel") == "habilitacion_o_entidad"
    assert subtipo_de("RESOLUCIÓN ARCOTEL-2025-0026: «DELEGACIONES DE COMPETENCIAS, FACULTADES Y ATRIBUCIONES»", "resolucion_arcotel") == "general"
    assert subtipo_de("RESOLUCIÓN 01-01SO-ARCOTEL-2026", "directorio") == "general"
    assert subtipo_de("resolucion_arcotel-2025-0006_primera_reforma_pac-signed", "resolucion_arcotel") == "administrativa_interna"
