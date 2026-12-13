"""Las pruebas nunca escriben en el reports/test_access.log real (es el registro de accesos al test, evidencia de la tesis)."""
import hashlib

import pytest

from src import guard


def _huella():
    r = guard.RUTA_LOG_REAL
    return hashlib.sha256(r.read_bytes()).hexdigest() if r.exists() else None


@pytest.fixture(autouse=True)
def log_de_acceso_aislado(tmp_path, monkeypatch):
    """Redirige el log a un archivo temporal y falla la prueba si, pese a ello, el log real cambió."""
    antes = _huella()
    monkeypatch.setattr(guard, "RUTA_LOG", tmp_path / "test_access.log")
    yield
    assert _huella() == antes, "la prueba modificó reports/test_access.log real"


def pytest_configure(config):
    config.addinivalue_line("markers", "cierres_reales: la prueba usa guard.PROPOSITOS_CERRADOS tal como está (los cierres reales de propósitos); las demás pruebas lo ven vacío")


@pytest.fixture(autouse=True)
def cierres_de_propositos_aislados(request, monkeypatch):
    """Los propósitos cerrados de verdad (puerta 3 y fases terminadas) no deben impedir que las pruebas sintéticas ejerciten esos caminos: salvo marca `cierres_reales`, el diccionario está vacío."""
    if request.node.get_closest_marker("cierres_reales") is None:
        monkeypatch.setattr(guard, "PROPOSITOS_CERRADOS", {})
