"""Configuración VERSIONADA del banco de experimentos, con huella.

Todo lo que puede cambiar una predicción vive en archivos de `configs/banco/<version>/`: prompt de sistema, plantilla de usuario, bloques de texto, ejemplos
few-shot (solo de train), parámetros de recuperación y parámetros por modelo. `MANIFEST.json` guarda el SHA-256 de cada archivo y una huella global; `cargar`
se NIEGA a usar una configuración cuyos archivos ya no coinciden con su manifiesto (cambiar una palabra exige sellar una versión nueva o volver a sellar,
y cambia la huella que va en cada predicción y en la clave de la caché).

Uso:  python -m src.banco.config --sellar [--version v1]      # escribe MANIFEST.json
      python -m src.banco.config --verificar [--version v1]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[2]
DIR = RAIZ / "configs" / "banco"
ARCHIVOS = ("sistema.md", "plantilla_usuario.md", "bloques.yaml", "ejemplos_fewshot.json", "rag.yaml", "parametros.yaml")


class ConfigInvalida(ValueError):
    pass


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _normalizar(b: bytes) -> bytes:
    return b.replace(b"\r\n", b"\n")          # la huella no depende de los finales de línea de cada sistema


def huellas_de(version: str, base: Path = DIR) -> dict[str, str]:
    return {n: _sha(_normalizar((base / version / n).read_bytes())) for n in ARCHIVOS}


def huella_global(huellas: dict[str, str]) -> str:
    return _sha("\n".join(f"{n}\t{huellas[n]}" for n in sorted(huellas)).encode("utf-8"))[:16]


def sellar(version: str = "v1", base: Path = DIR) -> dict:
    h = huellas_de(version, base)
    man = {"version": version, "archivos": h, "huella": huella_global(h)}
    (base / version / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


@dataclass(frozen=True)
class Config:
    version: str
    sistema: str
    plantilla: str
    bloques: dict
    ejemplos: list
    rag: dict
    parametros: dict
    huellas: dict
    huella: str

    def modelo(self, nombre: str) -> dict:
        if nombre not in self.parametros["modelos"]:
            raise ConfigInvalida(f"modelo desconocido: {nombre!r} (hay {sorted(self.parametros['modelos'])})")
        return self.parametros["modelos"][nombre]

    def brazo(self, nombre: str) -> dict:
        if nombre not in self.parametros["brazos"]:
            raise ConfigInvalida(f"brazo desconocido: {nombre!r} (hay {sorted(self.parametros['brazos'])})")
        return self.parametros["brazos"][nombre]

    def huella_de(self, modelo: str, brazo: str) -> str:
        """Versión exacta de configuración de una predicción: archivos + parámetros del modelo + definición del brazo."""
        extra = json.dumps({"modelo": self.modelo(modelo), "brazo": self.brazo(brazo), "comun": self.parametros["comun"]}, sort_keys=True)
        return _sha(f"{self.huella}|{modelo}|{brazo}|{extra}".encode("utf-8"))[:16]


def cargar(version: str = "v1", base: Path = DIR, *, verificar: bool = True) -> Config:
    d = base / version
    man_ruta = d / "MANIFEST.json"
    if not man_ruta.is_file():
        raise ConfigInvalida(f"{version}: falta MANIFEST.json (ejecute `python -m src.banco.config --sellar`)")
    man = json.loads(man_ruta.read_text(encoding="utf-8"))
    h = huellas_de(version, base)
    if verificar and h != man["archivos"]:
        cambiados = sorted(n for n in h if h[n] != man["archivos"].get(n))
        raise ConfigInvalida(f"{version}: los archivos {cambiados} ya no coinciden con MANIFEST.json; selle de nuevo o cree otra versión")
    leer = lambda n: _normalizar((d / n).read_bytes()).decode("utf-8")        # noqa: E731
    return Config(version=version, sistema=leer("sistema.md").strip(), plantilla=leer("plantilla_usuario.md"), bloques=yaml.safe_load(leer("bloques.yaml")),
                  ejemplos=json.loads(leer("ejemplos_fewshot.json")), rag=yaml.safe_load(leer("rag.yaml")), parametros=yaml.safe_load(leer("parametros.yaml")),
                  huellas=h, huella=huella_global(h))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", default="v1")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sellar", action="store_true")
    g.add_argument("--verificar", action="store_true")
    a = ap.parse_args(argv)
    if a.sellar:
        man = sellar(a.version)
        print(f"{a.version} sellada: huella {man['huella']}")
        return 0
    try:
        c = cargar(a.version)
    except ConfigInvalida as e:
        print("ERROR:", e)
        return 1
    print(f"{a.version} íntegra: huella {c.huella}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
