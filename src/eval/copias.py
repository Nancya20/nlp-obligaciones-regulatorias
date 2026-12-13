"""Fragmentos de evaluación con copia en el entrenamiento.

Decisión de la autora (2026-11-07): la cifra principal de desarrollo es la de **validation SIN copias de train**, porque es la comparable con la muestra de test (que ya excluye los
casi-duplicados de train). La cifra de validation completo se reporta como secundaria, y la evaluación final reporta test completo y test sin copias (`plan_analisis_estadistico.md`).

Una **copia** es un fragmento de evaluación cuyo texto es idéntico (mismo SHA-256) a uno de train, o que pertenece a un grupo de casi-duplicados (`grupo`, Jaccard de shingles >= 0,85;
-1 = sin grupo) que contiene algún fragmento de train. Solo se usan huellas y grupos: nada de lo que se calcula aquí exige imprimir el texto.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Sequence

import numpy as np

SIN_GRUPO = -1


def huella(texto: str) -> str:
    return hashlib.sha256(str(texto).encode("utf-8")).hexdigest()


def marcar_copias(huellas_eval: Sequence[str], grupos_eval: Sequence[int], huellas_train: Sequence[str], grupos_train: Sequence[int]) -> np.ndarray:
    """Máscara booleana: True si el fragmento de evaluación tiene una copia exacta o un casi-duplicado en train."""
    if len(huellas_eval) != len(grupos_eval) or len(huellas_train) != len(grupos_train):
        raise ValueError("huellas y grupos deben tener el mismo largo")
    h_tr = set(huellas_train)
    g_tr = {int(g) for g in grupos_train if g != SIN_GRUPO}
    return np.array([(h in h_tr) or (g != SIN_GRUPO and int(g) in g_tr) for h, g in zip(huellas_eval, grupos_eval)], dtype=bool)


def con_y_sin_copias(metrica: Callable[[Sequence, Sequence], float], y_true: Sequence, y_pred: Sequence, copia: Sequence[bool]) -> dict:
    """La métrica en tres subconjuntos: `sin_copias` (la cifra PRINCIPAL), `completo` (secundaria) y `solo_copias` (diagnóstico). `metrica(y_true, y_pred)` devuelve un número.
    Un subconjunto vacío da NaN en lugar de fallar."""
    y, p, c = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object), np.asarray(copia, dtype=bool)
    if not (len(y) == len(p) == len(c)):
        raise ValueError("y_true, y_pred y copia deben tener el mismo largo")

    def f(m):
        return float(metrica(y[m].tolist(), p[m].tolist())) if m.any() else float("nan")
    return {"n": int(len(y)), "n_con_copia": int(c.sum()), "n_sin_copia": int((~c).sum()), "proporcion_con_copia": float(c.mean()) if len(y) else float("nan"),
            "sin_copias": f(~c), "completo": f(np.ones(len(y), dtype=bool)), "solo_copias": f(c)}
