"""Caché en disco por (modelo, versión de configuración, brazo, frag_id): nunca se paga dos veces la misma llamada.

La clave incluye la huella de la configuración (`Config.huella_de(modelo, brazo)`): si cambia una palabra del prompt, un ejemplo o un parámetro, la clave cambia y
no se reutiliza nada viejo. Cada entrada es un JSON con la predicción, el modelo exacto, los tokens, el costo, la latencia, los intentos y, en R, lo recuperado.
Escritura atómica (archivo temporal + reemplazo): un corte a mitad de escritura no deja una entrada a medias.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path


def clave(modelo: str, huella_config: str, brazo: str, frag_id: str) -> str:
    return hashlib.sha256(f"{modelo}|{huella_config}|{brazo}|{frag_id}".encode("utf-8")).hexdigest()


class CacheDisco:
    def __init__(self, carpeta: Path):
        self.carpeta = Path(carpeta)
        self.carpeta.mkdir(parents=True, exist_ok=True)

    def _ruta(self, k: str) -> Path:
        return self.carpeta / k[:2] / f"{k}.json"

    def obtener(self, k: str) -> dict | None:
        r = self._ruta(k)
        if not r.is_file():
            return None
        try:
            return json.loads(r.read_text(encoding="utf-8"))
        except ValueError:              # entrada dañada por un corte: se ignora y se vuelve a pedir
            return None

    def guardar(self, k: str, entrada: dict) -> None:
        r = self._ruta(k)
        r.parent.mkdir(parents=True, exist_ok=True)
        texto = json.dumps(entrada, ensure_ascii=False)
        for intento in range(5):                                           # en Windows un antivirus o un indexador puede quitar o bloquear el temporal entre la escritura y el reemplazo: se reintenta
            tmp = r.with_name(f"{r.stem}.{os.getpid()}.{intento}.tmp")
            try:
                tmp.write_text(texto, encoding="utf-8")
                os.replace(tmp, r)
                return
            except (FileNotFoundError, PermissionError):
                tmp.unlink(missing_ok=True)
                if intento == 4:
                    raise
                time.sleep(0.2 * (intento + 1))

    def __len__(self) -> int:
        return sum(1 for _ in self.carpeta.rglob("*.json"))
