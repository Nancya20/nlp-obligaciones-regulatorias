"""Registro de experimentos (decisión de la autora, 2026-09-21): cada experimento queda identificado por su
`experiment_id`, con `code_hash` (sin git: snapshot de código, ver `src/reproducibility/snapshot.py`), `model_id`,
`prompt_version` y `dataset_version`. Ningún experimento se registra sin los cuatro.

Este módulo SOLO registra experimentos que corren dentro de `nlp_regulatorio` (entrenamiento y evaluación locales):
el contrato de ejecución con un sistema externo (formato en que devuelve predicciones y cómo se registran) es un
diseño aparte, pendiente de aprobación (punto 3 de las decisiones de la autora) — no se implementa aquí.
"""
from __future__ import annotations

import datetime as dt
import json
import secrets
from pathlib import Path

from ..reproducibility.snapshot import calcular_code_hash, listar_archivos_codigo, registrar_snapshot

RAIZ = Path(__file__).resolve().parents[2]


def _nuevo_id(code_hash: str) -> str:
    """`exp_<fecha-hora>_<8 car. del code_hash>_<3 bytes al azar>`: el sufijo al azar evita colisión si dos experimentos
    con el mismo código se registran en el mismo segundo; el prefijo de code_hash deja ver a simple vista qué
    experimentos comparten versión de código sin abrir el manifiesto."""
    return f"exp_{dt.datetime.now():%Y%m%d_%H%M%S}_{code_hash[:8]}_{secrets.token_hex(3)}"


def nuevo_experimento(model_id: str, prompt_version: str, dataset_version: str, metadata: dict | None = None,
                      raiz: Path | None = None, carpeta_experimentos: Path | None = None) -> dict:
    """Registra un experimento nuevo: calcula el `code_hash` de `raiz` (por defecto, la raíz de `nlp_regulatorio`),
    guarda (o reutiliza) su snapshot de código en `experiments/<experiment_id>/code_snapshot.zip`, y escribe el
    manifiesto en `experiments/<experiment_id>/manifest.json`. También añade una línea a `experiments/registro.jsonl`
    (índice de todos los experimentos, para listarlos sin abrir cada manifiesto).

    `metadata` es libre (p. ej. tipo de tarea, split evaluado, resultados) y nunca sustituye a los 4 campos
    obligatorios (`model_id`, `prompt_version`, `dataset_version`, `code_hash`) — si falta alguno de los tres que
    recibe esta función, lanza `ValueError` en vez de registrar un experimento incompleto.

    Devuelve el manifiesto completo (incluye `code_hash` aunque no se haya pasado como argumento: se calcula aquí)."""
    for campo, valor in (("model_id", model_id), ("prompt_version", prompt_version), ("dataset_version", dataset_version)):
        if not valor:
            raise ValueError(f"'{campo}' es obligatorio para registrar un experimento (no puede ser vacío)")
    raiz = Path(raiz) if raiz else RAIZ
    carpeta_experimentos = Path(carpeta_experimentos) if carpeta_experimentos else raiz / "experiments"
    archivos = listar_archivos_codigo(raiz)
    code_hash = calcular_code_hash(raiz, archivos)
    experiment_id = _nuevo_id(code_hash)
    carpeta = carpeta_experimentos / experiment_id
    snap = registrar_snapshot(raiz, carpeta, carpeta_experimentos)
    assert snap["code_hash"] == code_hash                      # mismo cálculo, dos veces: nunca deben divergir

    manifest = {
        "experiment_id": experiment_id,
        "fecha": dt.datetime.now().isoformat(timespec="seconds"),
        "code_hash": code_hash,
        "model_id": model_id,
        "prompt_version": prompt_version,
        "dataset_version": dataset_version,
        "metadata": metadata or {},
    }
    (carpeta / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    indice = carpeta_experimentos / "registro.jsonl"
    indice.parent.mkdir(parents=True, exist_ok=True)
    with open(indice, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(manifest, ensure_ascii=False) + "\n")
    return manifest


def listar_experimentos(raiz: Path | None = None, carpeta_experimentos: Path | None = None) -> list[dict]:
    """Todos los experimentos registrados, en el orden en que se crearon (lee `experiments/registro.jsonl`; [] si no existe)."""
    raiz = Path(raiz) if raiz else RAIZ
    carpeta_experimentos = Path(carpeta_experimentos) if carpeta_experimentos else raiz / "experiments"
    indice = carpeta_experimentos / "registro.jsonl"
    if not indice.exists():
        return []
    return [json.loads(linea) for linea in indice.read_text(encoding="utf-8").splitlines() if linea.strip()]
