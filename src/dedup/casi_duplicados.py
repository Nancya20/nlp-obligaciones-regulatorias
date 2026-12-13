"""Detección de duplicados exactos y casi-duplicados entre fragmentos (MinHash + LSH + Jaccard exacto).

Sin dependencias externas (datasketch no está instalado): firmas MinHash con numpy, bandas para
generar candidatos y verificación con Jaccard exacto sobre shingles de palabras. Determinista
dado (semilla, parámetros).
"""
from __future__ import annotations

import re
import unicodedata
import zlib
from collections import defaultdict

import numpy as np

_P = np.uint64((1 << 31) - 1)


def normalizar(texto: str) -> str:
    t = unicodedata.normalize("NFD", texto.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"[^a-z0-9ñ]+", " ", t)
    return t.strip()


def shingles(norm: str, k: int) -> np.ndarray:
    w = norm.split()
    if len(w) < k:
        gramas = [" ".join(w)] if w else []
    else:
        gramas = [" ".join(w[i:i + k]) for i in range(len(w) - k + 1)]
    return np.unique(np.fromiter((zlib.crc32(g.encode()) for g in gramas), dtype=np.uint64, count=len(gramas)))


def _jaccard(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    inter = np.intersect1d(a, b, assume_unique=True).size
    return inter / (a.size + b.size - inter)


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)   # el índice menor queda como raíz (determinista)


def agrupar(textos: list[str], k: int, umbral: float, num_perm: int, bandas: int,
            max_bucket: int, semilla: int) -> tuple[np.ndarray, dict]:
    """Devuelve (grupo por fragmento, estadísticas). grupo = índice raíz; -1 si no tiene par."""
    n = len(textos)
    norm = [normalizar(t) for t in textos]
    uf = _UF(n)

    # 1) duplicados exactos (texto normalizado idéntico)
    primero: dict[str, int] = {}
    unicos: list[int] = []
    n_exactos = 0
    for i, t in enumerate(norm):
        if t in primero:
            uf.union(primero[t], i); n_exactos += 1
        else:
            primero[t] = i; unicos.append(i)

    # 2) casi-duplicados entre representantes únicos
    rng = np.random.RandomState(semilla)
    a = rng.randint(1, (1 << 31) - 1, size=num_perm).astype(np.uint64)
    b = rng.randint(0, (1 << 31) - 1, size=num_perm).astype(np.uint64)
    filas = num_perm // bandas
    sh = {i: shingles(norm[i], k) for i in unicos}
    buckets: dict[tuple, list[int]] = defaultdict(list)
    for i in unicos:
        s = sh[i]
        if s.size == 0:
            continue
        firma = ((a[:, None] * s[None, :] + b[:, None]) % _P).min(axis=1)
        for banda in range(bandas):
            buckets[(banda, firma[banda * filas:(banda + 1) * filas].tobytes())].append(i)
    vistos: set[tuple[int, int]] = set()
    n_verificados = 0
    for miembros in buckets.values():
        if len(miembros) < 2:
            continue
        ref = miembros[:max_bucket]
        for pos, i in enumerate(ref):
            for j in ref[pos + 1:]:
                par = (i, j) if i < j else (j, i)
                if par in vistos:
                    continue
                vistos.add(par)
                n_verificados += 1
                if _jaccard(sh[i], sh[j]) >= umbral:
                    uf.union(i, j)

    raices = np.array([uf.find(i) for i in range(n)])
    conteo = defaultdict(int)
    for r in raices:
        conteo[r] += 1
    grupo = np.array([r if conteo[r] > 1 else -1 for r in raices])
    stats = {"fragmentos": n, "duplicados_exactos": n_exactos, "pares_verificados": n_verificados,
             "grupos": int(sum(1 for v in conteo.values() if v > 1)),
             "fragmentos_en_grupos": int((grupo >= 0).sum())}
    return grupo, stats
