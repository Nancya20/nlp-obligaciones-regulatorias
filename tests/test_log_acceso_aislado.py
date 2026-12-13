"""El log de accesos al test: las pruebas escriben en un temporal y nunca en la ruta real."""
import pytest

from src import guard


def test_las_pruebas_escriben_en_un_log_temporal(tmp_path):
    guard.autorizar_test("recurso_sintetico", "fase1_inventario")
    assert guard.RUTA_LOG != guard.RUTA_LOG_REAL
    assert "recurso_sintetico" in (tmp_path / "test_access.log").read_text(encoding="utf-8")


def test_escribir_en_la_ruta_real_desde_una_prueba_falla(monkeypatch):
    antes = guard.RUTA_LOG_REAL.read_bytes() if guard.RUTA_LOG_REAL.exists() else None
    monkeypatch.setattr(guard, "RUTA_LOG", guard.RUTA_LOG_REAL)        # simula a quien quite la redirección
    with pytest.raises(RuntimeError, match="log real"):
        guard.autorizar_test("recurso_sintetico", "fase1_inventario")
    assert (guard.RUTA_LOG_REAL.read_bytes() if guard.RUTA_LOG_REAL.exists() else None) == antes


def test_la_denegacion_tambien_va_al_temporal(tmp_path):
    with pytest.raises(guard.TestAccessError):
        guard.autorizar_test("recurso_sintetico", "entrenamiento")
    assert "DENEGADO" in (tmp_path / "test_access.log").read_text(encoding="utf-8")
