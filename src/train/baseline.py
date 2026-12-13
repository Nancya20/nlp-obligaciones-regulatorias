"""Líneas base de la Tarea A (objetivo específico 3 de la propuesta de tesis): "un sistema de reglas sobre
marcadores deónticos y un clasificador clásico (TF-IDF con regresión logística/SVM) que establezcan un piso de
desempeño frente al cual contrastar los modelos de lenguaje".

No depende de GPU ni del ground truth definitivo -- se puede entrenar/evaluar en cuanto exista CUALQUIER conjunto
etiquetado real (el piloto adjudicado, o eventualmente el gold congelado). Este módulo NO entrena nada con datos
reales todavía: los tests usan ejemplos sintéticos, verificables a mano, igual que el resto del repositorio
mientras Fase 5 (ground truth) sigue en curso.

Dos líneas base, deliberadamente simples:

1. `clasificar_reglas`: reutiliza el MISMO detector de marcadores deónticos que `src/segment/heuristica_modal.py`
   usa para estratificar el muestreo -- pero aquí el uso es distinto y sí está permitido: como PREDICCIÓN de un
   baseline a evaluar contra el gold (no como etiqueta ni como sustituto de anotación humana). La regla que
   prohíbe usar `heur_modal` como gold sigue vigente en `heuristica_modal.py`; lo que cambia aquí es que ahora se
   compara explícitamente contra la verdad, en vez de solo estratificar.
2. `entrenar_tfidf`: TF-IDF + regresión logística o SVM lineal (scikit-learn), con pesos balanceados por clase
   (las clases raras -- PROHIBICION, POTESTAD -- son minoritarias por diseño, ver `config.yaml: muestreo.cuotas_heur_modal`).
"""
from __future__ import annotations

from typing import Literal, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

from ..annotation.registro_anotaciones import CLASES_TAREA_A, TIPOS_NORMATIVOS
from ..eval.metricas_aprobado import DEST_VACIO, ETIQUETAS_DESTINATARIO, normalizar
from ..segment.heuristica_modal import detectar


def clasificar_reglas(texto: str) -> str:
    """Predicción del baseline de reglas para un fragmento: una de `CLASES_TAREA_A`. Envuelve
    `heuristica_modal.detectar` (mismas reglas de marcadores deónticos) solo para traducir su salida en minúsculas
    a la convención de mayúsculas de la Tarea A -- ver la nota del módulo sobre por qué este uso sí es válido."""
    principal = detectar(texto)["heur_modal"]
    etiqueta = principal.upper()
    if etiqueta not in CLASES_TAREA_A:
        raise AssertionError(f"heuristica_modal devolvió una clase inesperada: {principal!r}")
    return etiqueta


def entrenar_tfidf(textos: Sequence[str], etiquetas: Sequence[str], modelo: Literal["logreg", "svm"] = "logreg",
                   semilla: int = 42, max_features: int | None = 20_000, ngram_range: tuple[int, int] = (1, 2)) -> Pipeline:
    """Entrena TF-IDF + (regresión logística | SVM lineal) sobre `textos`/`etiquetas` reales (una etiqueta de
    `CLASES_TAREA_A` por fragmento). `class_weight="balanced"` porque las clases están desbalanceadas por diseño
    del muestreo. Lanza `ValueError` si `modelo` no es uno de los dos soportados o si hay menos de 2 clases
    distintas en `etiquetas` (no se puede entrenar un clasificador con una sola clase)."""
    if len(textos) != len(etiquetas):
        raise ValueError("textos y etiquetas deben tener el mismo largo")
    if len(set(etiquetas)) < 2:
        raise ValueError("se necesitan al menos 2 clases distintas en etiquetas para entrenar")
    if modelo == "logreg":
        clf = LogisticRegression(max_iter=2000, random_state=semilla, class_weight="balanced")
    elif modelo == "svm":
        clf = LinearSVC(random_state=semilla, class_weight="balanced")
    else:
        raise ValueError(f"modelo debe ser 'logreg' o 'svm', no {modelo!r}")
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, sublinear_tf=True)),
        ("clf", clf),
    ])
    pipe.fit(list(textos), list(etiquetas))
    return pipe


def predecir_tfidf(pipeline: Pipeline, textos: Sequence[str]) -> list[str]:
    """Predicciones del pipeline entrenado por `entrenar_tfidf` sobre fragmentos nuevos."""
    return list(pipeline.predict(list(textos)))


# ================================================================================================ ESQUEMA APROBADO (es_obligacion + pares)
# Las 6 clases antiguas se TRADUCEN al esquema aprobado con la tabla del documento del mapeo (`docs/decisiones/mapeo_tipo_destinatario_*.md`, §1).
# Cada una de las seis tiene traducción. El destinatario de OBLIGACION y PROHIBICION solo es derivable si hay SUJETO (sujeto_tipo), y el baseline
# de reglas no detecta sujetos: queda VACÍO, nunca inventado. PERMISO y POTESTAD son «directos» (operador y regulador).
TRADUCCION_CLASE_ANTIGUA = {
    "OBLIGACION": {"es_obligacion": "si", "pares": [{"tipo": "mandato", "destinatario": None}]},
    "PROHIBICION": {"es_obligacion": "si", "pares": [{"tipo": "prohibicion", "destinatario": None}]},
    "PERMISO": {"es_obligacion": "si", "pares": [{"tipo": "habilitacion", "destinatario": "operador"}]},
    "POTESTAD": {"es_obligacion": "si", "pares": [{"tipo": "habilitacion", "destinatario": "regulador"}]},
    "CONSTITUTIVA": {"es_obligacion": "no", "subtipo_no_obligacion": "constitutiva"},
    "NINGUNA": {"es_obligacion": "no"},
}


def decision_desde_clase(clase: str) -> dict:
    """Decisión del esquema aprobado equivalente a una de las 6 clases antiguas (copia: el llamador puede modificarla)."""
    if clase not in TRADUCCION_CLASE_ANTIGUA:
        raise ValueError(f"clase fuera de las seis clases antiguas: {clase!r}")
    d = TRADUCCION_CLASE_ANTIGUA[clase]
    return {**d, **({"pares": [dict(p) for p in d["pares"]]} if "pares" in d else {})}


def clasificar_reglas_aprobado(texto: str) -> dict:
    """Baseline de reglas en el esquema aprobado: el detector de marcadores deónticos traducido con `TRADUCCION_CLASE_ANTIGUA`."""
    return decision_desde_clase(clasificar_reglas(texto))


def _clasificador(modelo: str, semilla: int):
    if modelo == "logreg":
        return LogisticRegression(max_iter=2000, random_state=semilla, class_weight="balanced")
    if modelo == "svm":
        return LinearSVC(random_state=semilla, class_weight="balanced")
    raise ValueError(f"modelo debe ser 'logreg' o 'svm', no {modelo!r}")


def _tfidf_multietiqueta(textos: Sequence[str], conjuntos: Sequence[Sequence[str]], etiquetas: Sequence[str], modelo: str, semilla: int,
                         max_features: int | None, ngram_range: tuple[int, int]) -> Pipeline:
    pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=ngram_range, sublinear_tf=True)),
                     ("clf", OneVsRestClassifier(_clasificador(modelo, semilla)))])
    pipe.fit(list(textos), MultiLabelBinarizer(classes=list(etiquetas)).fit_transform(conjuntos))
    return pipe


def entrenar_tfidf_aprobado(textos: Sequence[str], decisiones: Sequence[dict], modelo: Literal["logreg", "svm"] = "logreg", semilla: int = 42,
                            max_features: int | None = 20_000, ngram_range: tuple[int, int] = (1, 2)) -> dict:
    """Tres cabezas TF-IDF: `es_obligacion` (binaria, todos los fragmentos), `tipo` y `destinatario` (multietiqueta, entrenadas SOLO con las obligaciones
    del gold; el vacío es una etiqueta más del destinatario). Lanza ValueError si faltan las dos clases de es_obligacion o no hay obligaciones."""
    if len(textos) != len(decisiones):
        raise ValueError("textos y decisiones deben tener el mismo largo")
    norm = [normalizar(d, gold=True) for d in decisiones]
    es = entrenar_tfidf(textos, [n["es"] for n in norm], modelo, semilla, max_features, ngram_range)
    ob = [i for i, n in enumerate(norm) if n["es"] == "si"]
    if not ob:
        raise ValueError("no hay obligaciones en las decisiones: no se puede entrenar tipo ni destinatario")
    t_ob = [textos[i] for i in ob]
    tipo = _tfidf_multietiqueta(t_ob, [sorted(norm[i]["tipos"]) for i in ob], TIPOS_NORMATIVOS, modelo, semilla, max_features, ngram_range)
    dest = _tfidf_multietiqueta(t_ob, [sorted(norm[i]["destinatarios"]) for i in ob], ETIQUETAS_DESTINATARIO, modelo, semilla, max_features, ngram_range)
    return {"es": es, "tipo": tipo, "destinatario": dest}


def _elegir(puntajes, etiquetas: Sequence[str]) -> list[list[str]]:
    """Etiquetas con puntaje > 0 por fila; si ninguna, la de mayor puntaje (una obligación predicha siempre tiene tipo y destinatario)."""
    out = []
    for fila in puntajes:
        elegidas = [e for e, v in zip(etiquetas, fila) if v > 0]
        out.append(elegidas or [etiquetas[int(max(range(len(fila)), key=lambda k: fila[k]))]])
    return out


def predecir_tfidf_aprobado(modelos: dict, textos: Sequence[str]) -> list[dict]:
    """Decisiones del esquema aprobado. Los pares son el producto de los tipos y los destinatarios predichos: el modelo no predice qué tipo va con
    qué destinatario (simplificación declarada). `vacio` se traduce a destinatario None."""
    textos = list(textos)
    es = predecir_tfidf(modelos["es"], textos)
    idx = [i for i, e in enumerate(es) if e == "si"]
    salida: list[dict] = [{"es_obligacion": "no"} for _ in textos]
    if idx:
        t_si = [textos[i] for i in idx]
        tipos = _elegir(modelos["tipo"].decision_function(t_si), TIPOS_NORMATIVOS)
        dests = _elegir(modelos["destinatario"].decision_function(t_si), ETIQUETAS_DESTINATARIO)
        for i, ts, ds in zip(idx, tipos, dests):
            salida[i] = {"es_obligacion": "si", "pares": [{"tipo": t, "destinatario": None if d == DEST_VACIO else d} for t in ts for d in ds]}
    return salida

