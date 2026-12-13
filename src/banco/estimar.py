"""Costo estimado ANTES de correr: prueba en la submuestra de validation y corrida final en test (sin abrir test).

Tokens: sin llamar a ninguna API se estiman por caracteres (español jurídico ≈ 3,3 caracteres por token; margen de ±25 %). La salida incluye los tokens de razonamiento
(supuesto bajo/central/alto según el esfuerzo mínimo de cada modelo). La corrida final en test usa el MISMO promedio de tokens por fragmento que la submuestra de
validation (no se lee ningún texto de test; solo se usa el número de fragmentos de la muestra v4, 196). Reintentos de validación: factor 1,05 (central).

Uso:  python -m src.banco.estimar [--version v1] [--n-test 196]
"""
from __future__ import annotations

import argparse

import pandas as pd

from .config import cargar
from .gasto import estimar as costo
from .muestra import muestra_validacion
from .prompts import construir_prompt
from .rag import Indice, cargar_corpus

CARACTERES_POR_TOKEN = 3.3
SALIDA_JSON = 110                                    # tokens del JSON de respuesta (decisión + evidencia)
ESCENARIOS = ("bajo", "central", "alto")             # los tokens de razonamiento por escenario salen de `razonamiento_supuesto_tokens` de cada modelo (NO medidos)


def tokens(texto: str) -> float:
    return len(texto) / CARACTERES_POR_TOKEN


def tokens_por_brazo(cfg, muestra: pd.DataFrame, indice=None) -> dict:
    out = {}
    for brazo in cfg.parametros["brazos"]:
        if brazo == "R" and indice is None:
            continue
        medias = []
        for f in muestra.itertuples():
            ctx = indice.recuperar(f.texto, f.doc_id, None if pd.isna(f.grupo) else int(f.grupo)) if brazo == "R" else None
            s, u = construir_prompt(cfg, brazo, f.texto, ctx)
            medias.append(tokens(s) + tokens(u))
        out[brazo] = sum(medias) / len(medias)
    return out


def tabla(cfg, muestra, n_prueba: int, n_test: int, indice=None) -> list[dict]:
    t_in = tokens_por_brazo(cfg, muestra, indice)
    filas = []
    for modelo, p in cfg.parametros["modelos"].items():
        if not p.get("estudio"):
            continue                                  # el modelo local de la demo no es un brazo del estudio y no cuesta
        for brazo, ti in t_in.items():
            fila = {"modelo": modelo, "brazo": brazo, "tokens_entrada_por_llamada": round(ti)}
            for nombre, n in (("prueba_validation", n_prueba), ("corrida_test", n_test)):
                for esc in ESCENARIOS:
                    rz = p["razonamiento_supuesto_tokens"][esc]
                    fila[f"{nombre}_{esc}"] = costo(p["precios"], n, ti, SALIDA_JSON + rz, factor_reintentos=1.05)["usd"]
            filas.append(fila)
    return filas


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", default="v1")
    ap.add_argument("--n-test", type=int, default=196)
    a = ap.parse_args(argv)
    cfg = cargar(a.version)
    m = muestra_validacion()
    indice = Indice(cargar_corpus(cfg.rag), cfg.rag)
    filas = tabla(cfg, m, len(m), a.n_test, indice)
    df = pd.DataFrame(filas)
    print(f"submuestra de validation: {len(m)} fragmentos, {m.doc_id.nunique()} documentos; caracteres medios {m.texto.str.len().mean():.0f}")
    print(df.to_string(index=False))
    tot = df[[c for c in df.columns if c.startswith(("prueba_", "corrida_"))]].sum()
    print("\nTotal de las 6 combinaciones (2 modelos × 3 brazos):")
    print(tot.round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
