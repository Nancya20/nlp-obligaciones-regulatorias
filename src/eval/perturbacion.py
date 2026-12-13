"""Prueba de perturbación: control de contaminación de los LLM sobre el test.

Idea: los mismos fragmentos del test, parafraseados sin cambiar su sentido normativo (la fuerza deóntica, los
destinatarios, las cifras y los plazos). Un LLM que haya visto el texto original en su preentrenamiento cae más
al evaluarlo parafraseado que un modelo de control que no lo vio (encoders ajustados solo con datos < T1).

Este módulo NO genera paráfrasis (eso lo hará un LLM con revisión humana, ver docs/prueba_perturbacion.md):
solo verifica las paráfrasis, arma el conjunto y compara los resultados de forma pareada.
El acceso al test gold pasa por src/guard.py: solo el script de evaluación final puede abrirlo.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from pathlib import Path

import numpy as np

from ..guard import autorizar_test

_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_SIGLAS = re.compile(r"\b[A-ZÁÉÍÓÚÑ]{3,8}\b")


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFD", t.lower())
    return re.sub(r"[^a-z0-9ñ ]+", " ", "".join(c for c in t if unicodedata.category(c) != "Mn")).strip()


def _gramas(t: str, k: int = 5) -> set[str]:
    t = _norm(t).replace(" ", "_")
    return {t[i:i + k] for i in range(max(0, len(t) - k + 1))}


def similitud(a: str, b: str) -> float:
    """Jaccard de 5-gramas de caracteres: 1 = copia literal, 0 = nada en común."""
    ga, gb = _gramas(a), _gramas(b)
    return len(ga & gb) / len(ga | gb) if (ga | gb) else 0.0


def verificar_parafrasis(original: str, parafrasis: str, banda_sim=(0.10, 0.60), banda_largo=(0.6, 1.6)) -> dict:
    """Comprobaciones automáticas. NO sustituyen la revisión humana de que la etiqueta se conserva."""
    s = similitud(original, parafrasis)
    largo = len(parafrasis) / max(1, len(original))
    checks = {
        "numeros_conservados": sorted(_NUM.findall(original)) == sorted(_NUM.findall(parafrasis)),
        "siglas_conservadas": set(_SIGLAS.findall(original)) <= set(_SIGLAS.findall(parafrasis)),
        "largo_en_banda": banda_largo[0] <= largo <= banda_largo[1],
        "reescritura_real": s <= banda_sim[1],        # no es una copia con retoques mínimos
        "mismo_tema": s >= banda_sim[0],              # sigue hablando de lo mismo
    }
    return {**checks, "similitud": round(s, 3), "aprobada_auto": all(checks.values())}


def cargar_conjunto(ruta_parafrasis: Path, ruta_gold: Path, proposito: str) -> list[dict]:
    """Une el test gold con sus paráfrasis verificadas. Solo el propósito 'eval_final' puede abrir el gold.

    Cada línea de ruta_parafrasis: {frag_id, parafrasis, revision_humana: {revisores: [...], preserva_etiqueta: bool}}.
    Se incluyen únicamente las que pasan las comprobaciones automáticas Y la revisión humana.
    """
    autorizar_test(str(ruta_gold), proposito, gold=True)
    lineas_gold = [ln for ln in Path(ruta_gold).read_text(encoding="utf-8").splitlines() if ln.strip()]
    gold = {g["frag_id"]: g for g in map(json.loads, lineas_gold)}
    out = []
    for linea in Path(ruta_parafrasis).read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        p = json.loads(linea)
        g = gold.get(p["frag_id"])
        if not g:
            continue
        chk = verificar_parafrasis(g["texto"], p["parafrasis"])
        if chk["aprobada_auto"] and p.get("revision_humana", {}).get("preserva_etiqueta") is True:
            out.append({**g, "texto_original": g["texto"], "texto": p["parafrasis"], "verificacion": chk})
    return out


# ------------------------------------------------------------------ estadística pareada
def macro_f1(y_true, y_pred, clases) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    f1s = []
    for c in clases:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def mcnemar_exacto(correcto_orig, correcto_par) -> dict:
    """b = acierta el original y falla el parafraseado; c = al revés. p bilateral exacto (binomial, p=0,5)."""
    o, p = np.asarray(correcto_orig, dtype=bool), np.asarray(correcto_par, dtype=bool)
    b, c = int(np.sum(o & ~p)), int(np.sum(~o & p))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p": 1.0}
    k = min(b, c)
    cola = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"b": b, "c": c, "p": min(1.0, 2 * cola)}


def caida_pareada(y_true, pred_orig, pred_par, clases, n_boot: int = 2000, semilla: int = 42) -> dict:
    """Caída de macro-F1 (original − parafraseado) con IC 95 % por bootstrap pareado sobre fragmentos."""
    y, po, pp = np.asarray(y_true), np.asarray(pred_orig), np.asarray(pred_par)
    delta = macro_f1(y, po, clases) - macro_f1(y, pp, clases)
    rng = np.random.RandomState(semilla)
    n = len(y)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, n, n)
        boots[i] = macro_f1(y[idx], po[idx], clases) - macro_f1(y[idx], pp[idx], clases)
    return {"caida_macro_f1": round(delta, 4), "ic95": (round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)),
            "mcnemar": mcnemar_exacto(po == y, pp == y), "n": int(n)}


def caida_diferencial(y_true, llm_orig, llm_par, ctl_orig, ctl_par, clases, n_boot: int = 2000, semilla: int = 42) -> dict:
    """(caída del LLM) − (caída del modelo de control), con IC 95 % por bootstrap pareado.
    Un valor positivo y con IC por encima de 0 es compatible con memorización del texto original."""
    y, a, b, c, d = map(np.asarray, (y_true, llm_orig, llm_par, ctl_orig, ctl_par))

    def dif(idx):
        return (macro_f1(y[idx], a[idx], clases) - macro_f1(y[idx], b[idx], clases)) - \
               (macro_f1(y[idx], c[idx], clases) - macro_f1(y[idx], d[idx], clases))
    todo = np.arange(len(y))
    rng = np.random.RandomState(semilla)
    boots = [dif(rng.randint(0, len(y), len(y))) for _ in range(n_boot)]
    return {"diferencia_de_caidas": round(dif(todo), 4), "ic95": (round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)), "n": len(y)}
