"""Snapshot de código por experimento (decisión de la autora, 2026-09-21): no se usa git en `nlp_regulatorio` (ella mantiene
copias de versión en su máquina; el control de versiones llega más adelante, al integrar con la aplicación). En su lugar,
cada experimento guarda un `code_hash` determinista del código+config que lo produjo y una copia comprimida de ese código.

`code_hash` = SHA-256 sobre los archivos de código y configuración de una raíz de proyecto: `.py`, `.yaml`/`.yml`, `.toml` y
archivos de dependencias (`requirements*.txt`, `poetry.lock`, `Pipfile.lock`, `uv.lock`). Se EXCLUYEN explícitamente datos,
modelos, PDF, `.env` y cualquier archivo cuyo nombre sugiera secretos/confidencialidad, además de directorios de datos,
control de versiones y cachés. El cálculo es determinista: los archivos se ordenan por ruta relativa (POSIX) antes de
hashear, así que el mismo árbol de archivos produce siempre el mismo hash sin importar el orden del sistema de archivos.

Este módulo es agnóstico de proyecto (`raiz` es un parámetro): la misma función sirve para tomar el snapshot de
`nlp_regulatorio` HOY y, cuando se apruebe (decisión de la autora, punto 5), el snapshot congelado del corpus.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import zipfile
from pathlib import Path
from typing import Sequence

EXTENSIONES_CODIGO = (".py", ".yaml", ".yml", ".toml")
_PATRON_DEPENDENCIAS = re.compile(r"^(requirements.*\.txt|poetry\.lock|Pipfile\.lock|uv\.lock)$", re.IGNORECASE)

# Directorios que nunca aportan código/config: datos, artefactos generados, control de versiones, cachés y entornos.
EXCLUIR_DIRS = {".git", "__pycache__", "data", "outputs", "reports", "experiments", "annotation",
                ".venv", "venv", "env", "node_modules", "tools", ".pytest_cache", ".mypy_cache"}
# Nombres de archivo que, aunque tengan una extensión de código/config, nunca se incluyen (secretos/confidenciales).
_PATRON_EXCLUIDO = re.compile(r"(^|[_./\\])(\.env|secrets?|credencial(es)?|confidencial(es)?|api[_-]?keys?)([_./\\]|$)", re.IGNORECASE)


def listar_archivos_codigo(raiz: Path, extensiones: Sequence[str] = EXTENSIONES_CODIGO, incluir_dependencias: bool = True,
                           excluir_dirs: set[str] = EXCLUIR_DIRS) -> list[Path]:
    """Rutas relativas (a `raiz`) de todos los archivos de código/config elegibles, ordenadas por ruta POSIX (determinismo)."""
    raiz = Path(raiz)
    ext = {e.lower() for e in extensiones}
    elegibles: list[Path] = []
    for p in raiz.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(raiz)
        if any(parte in excluir_dirs and not (parte == "annotation" and rel.parts[0] == "src")
               for parte in rel.parts[:-1]):
            continue
        if _PATRON_EXCLUIDO.search(str(rel)):
            continue
        es_codigo = p.suffix.lower() in ext
        es_dependencia = incluir_dependencias and bool(_PATRON_DEPENDENCIAS.match(p.name))
        if es_codigo or es_dependencia:
            elegibles.append(rel)
    return sorted(elegibles, key=lambda r: r.as_posix())


def calcular_code_hash(raiz: Path, archivos: list[Path] | None = None, **kw) -> str:
    """SHA-256 determinista sobre (ruta POSIX, hash del contenido) de cada archivo elegible, en orden de ruta.
    No es un simple hash de la concatenación de bytes: así un archivo vacío no puede confundirse con uno ausente,
    y el hash de cada archivo se calcula aparte antes de combinarlos (evita ambigüedad de separadores)."""
    archivos = archivos if archivos is not None else listar_archivos_codigo(raiz, **kw)
    h = hashlib.sha256()
    for rel in archivos:                                   # ya ordenados por ruta
        contenido = (Path(raiz) / rel).read_bytes()
        h.update(rel.as_posix().encode("utf-8"))
        h.update(b"\x00")
        h.update(hashlib.sha256(contenido).digest())
        h.update(b"\x00")
    return h.hexdigest()


def guardar_zip(raiz: Path, destino: Path, archivos: list[Path]) -> None:
    """Zip determinista (fecha fija en cada entrada, orden ya determinista) del código/config elegible."""
    raiz, destino = Path(raiz), Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in archivos:
            info = zipfile.ZipInfo(rel.as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, (raiz / rel).read_bytes())


def _enlazar_o_copiar(origen: Path, destino: Path) -> None:
    if destino.exists():
        return
    try:
        os.link(origen, destino)                            # mismo contenido, sin duplicar bytes en disco (mismo volumen)
    except OSError:
        shutil.copy2(origen, destino)                        # p. ej. entre volúmenes distintos: copia normal


def registrar_snapshot(raiz: Path, carpeta_experimento: Path, carpeta_experimentos: Path | None = None, **kw) -> dict:
    """Calcula el `code_hash` de `raiz` y deja `carpeta_experimento/code_snapshot.zip`. Si ya existe un snapshot con el
    mismo hash (`carpeta_experimentos/_snapshots/<hash>.zip`), lo reutiliza (enlace, o copia si el enlace no es posible)
    en vez de comprimir el código de nuevo: mismo contenido, sin duplicar el trabajo de compresión ni el espacio en disco.

    `carpeta_experimentos` es la carpeta raíz de experimentos (por defecto, el padre de `carpeta_experimento`); se pasa
    aparte porque `nuevo_experimento()` de `src/experiments/registro.py` ya conoce esa raíz y evita recalcularla.

    Devuelve {"code_hash", "n_archivos", "code_snapshot" (ruta), "reutilizado" (bool)}."""
    raiz, carpeta_experimento = Path(raiz), Path(carpeta_experimento)
    carpeta_experimentos = Path(carpeta_experimentos) if carpeta_experimentos else carpeta_experimento.parent
    archivos = listar_archivos_codigo(raiz, **kw)
    code_hash = calcular_code_hash(raiz, archivos)
    canonico = carpeta_experimentos / "_snapshots" / f"{code_hash}.zip"
    destino_zip = carpeta_experimento / "code_snapshot.zip"
    carpeta_experimento.mkdir(parents=True, exist_ok=True)
    reutilizado = canonico.exists()
    if not reutilizado:
        guardar_zip(raiz, canonico, archivos)
    _enlazar_o_copiar(canonico, destino_zip)
    return {"code_hash": code_hash, "n_archivos": len(archivos), "code_snapshot": str(destino_zip), "reutilizado": reutilizado}
