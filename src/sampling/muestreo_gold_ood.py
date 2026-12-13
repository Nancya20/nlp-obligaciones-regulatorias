"""Muestreo del gold_ood (dominio `general`, fuera de dominio): ~100 fragmentos estratificados por jerarquía, con
tope por documento, semilla fija. **FASE POSTERIOR DE ANOTACIÓN** (decisión de la autora, 2026-09-22): esta muestra
NO es para el piloto de acuerdo entre anotadores — ese usa el gold de `telecom`
(`src/sampling/muestreo_test.py`). Como ese módulo, este **no genera etiquetas**.

**Advertencia de contaminación** (`config.yaml: dominios.general.advertencia_contaminacion`): gold_ood NO es un
conjunto libre de contaminación — los códigos y leyes generales llevan años publicados y es esperable que estén en
el preentrenamiento de cualquier LLM. Toda comparación contra LLM sobre este conjunto debe repetir esta advertencia.

Entrada: `data/interim/fragmentos.parquet` (candidatos de dominio `general` con `split == "gold_ood"`, excluyendo
los que comparten texto con telecom — `excluir_gold_ood`, ya calculado por `run_fase1.marcar_tabulares`).
Salida:  `data/sampling/gold_ood_<version>/{muestra.parquet, MANIFEST.json}`, `reports/muestreo_gold_ood_<version>.md`.

Uso:  python -m src.sampling.muestreo_gold_ood [--version v1] [--objetivo N] [--tope N]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import cargar
from ..corpus.confidencial import exigir_citables, ids_confidenciales


def cargar_pool(interim: Path) -> pd.DataFrame:
    frags = pd.read_parquet(interim / "fragmentos.parquet")
    pool = frags[frags.candidato & (frags.dominio == "general") & (frags.split == "gold_ood")
                & ~frags.excluir_gold_ood.fillna(False) & ~frags.confidencial.fillna(False)]
    return pool.copy()


def capacidad(pool: pd.DataFrame, tope: int) -> int:
    return int(pool.groupby("doc_id").size().clip(upper=tope).sum())


def seleccionar(pool: pd.DataFrame, n: int, tope: int, semilla: int) -> pd.DataFrame:
    """Voraz por déficit de jerarquía (proporcional a su peso en el pool), tope por documento, reparte entre
    documentos del mismo estrato antes de repetir uno. Determinista dada la semilla."""
    rng = np.random.default_rng(semilla)
    pool = pool.sort_values(["doc_id", "frag_id"]).reset_index(drop=True)
    n = min(n, capacidad(pool, tope))
    jerarquias = sorted(pool.jerarquia.dropna().unique())
    peso = pool.groupby("jerarquia").size()
    objetivo_jer = {j: n * peso.get(j, 0) / peso.sum() for j in jerarquias}
    disp: dict[str, dict[str, list[int]]] = {j: {} for j in jerarquias}
    for (j, doc), g in pool.groupby(["jerarquia", "doc_id"]):
        idx = list(g.index)
        rng.shuffle(idx)
        disp[j][doc] = idx
    por_doc_tomados: Counter = Counter()
    tomados_jer: Counter = Counter()
    elegidos: list[int] = []
    orden_sel: list[int] = []
    while len(elegidos) < n:
        candidatas = [j for j in jerarquias if any(idx and por_doc_tomados[d] < tope for d, idx in disp[j].items())]
        if not candidatas:
            break
        j = max(candidatas, key=lambda x: objetivo_jer[x] - tomados_jer[x])
        docs_ok = [d for d, idx in disp[j].items() if idx and por_doc_tomados[d] < tope]
        menor = min(por_doc_tomados[d] for d in docs_ok)
        empatados = sorted(d for d in docs_ok if por_doc_tomados[d] == menor)
        doc = empatados[int(rng.integers(0, len(empatados)))]
        i = disp[j][doc].pop()
        por_doc_tomados[doc] += 1
        tomados_jer[j] += 1
        elegidos.append(i)
        orden_sel.append(len(elegidos))
    sel = pool.loc[elegidos].copy()
    sel["orden_seleccion"] = orden_sel
    return sel.reset_index(drop=True)


def hash_muestra(m: pd.DataFrame) -> str:
    filas = sorted(f"{r.frag_id}\t{hashlib.sha256(str(r.texto).encode('utf-8')).hexdigest()}" for r in m.itertuples())
    return hashlib.sha256(chr(10).join(filas).encode("utf-8")).hexdigest()


def _md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    filas = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    filas += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return chr(10).join(filas) + chr(10)


def escribir_informe(ruta: Path, cfg: dict, pool: pd.DataFrame, m: pd.DataFrame, params: dict, nombres: pd.Series, h: str) -> None:
    L: list[str] = []
    A = L.append
    n, tope = params["objetivo"], params["tope"]
    A(f"# Muestreo de gold_ood — {params['version']}\n")
    A("> **FASE POSTERIOR DE ANOTACIÓN** (decisión de la autora, 2026-09-22): esta muestra no es para el piloto de "
      "acuerdo entre anotadores (ese usa el gold de `telecom`, `reports/muestreo_test_*.md`). Se genera para dejar "
      "lista la infraestructura, no para anotar todavía.\n")
    A("> **gold_ood NO es un conjunto libre de contaminación**: los códigos y leyes generales llevan años "
      "publicados y es esperable que estén en el preentrenamiento de cualquier LLM. Toda comparación contra LLM "
      "sobre este conjunto debe repetir esta advertencia.\n")
    A(f"Semilla {params['semilla']} · config `{cfg['_hash']}` · muestra sha256 `{h[:16]}…`. El muestreo **no genera "
      "etiquetas**. Este informe solo trae conteos: ningún texto de fragmento.\n")
    A("## 1. Resultado frente al objetivo\n")
    maximo = capacidad(pool, tope)
    A(_md(pd.DataFrame([("Objetivo", n), ("Tope por documento", tope), ("Fragmentos candidatos del pool (gold_ood, sin compartir con telecom)", len(pool)),
                        ("… de documentos", pool.doc_id.nunique()), (f"Máximo alcanzable con el tope de {tope}", maximo),
                        ("**Tamaño de la muestra**", f"**{len(m)}**")], columns=["concepto", "valor"])))
    A("## 2. Documentos\n")
    d = pool.groupby("doc_id").agg(pool=("frag_id", "count")).join(m.groupby("doc_id").size().rename("en_la_muestra")).fillna(0).astype(int)
    d["archivo"] = [str(nombres.get(i, i))[:70] for i in d.index]
    A(_md(d.reset_index(drop=True)[["archivo", "pool", "en_la_muestra"]]))
    A("## 3. Jerarquía: pool vs. muestra\n")
    t = pd.DataFrame({"pool": pool.groupby("jerarquia").size(), "muestra": m.groupby("jerarquia").size()}).fillna(0).astype(int)
    A(_md(t.reset_index().rename(columns={"index": "jerarquia"})))
    A("## 4. Reproducibilidad\n")
    A(f"`python -m src.sampling.muestreo_gold_ood --version {params['version']} --tope {tope} --objetivo {n}` con "
      f"semilla {params['semilla']} y el mismo `fragmentos.parquet` regenera esta muestra.\n")
    ruta.write_text(chr(10).join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Muestreo de gold_ood (fase posterior de anotación, no genera etiquetas)")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--objetivo", type=int, default=None)
    ap.add_argument("--tope", type=int, default=10)
    args = ap.parse_args()
    cfg = cargar()
    raiz: Path = cfg["_raiz"]
    n = args.objetivo or int(cfg["muestreo"]["gold_fragmentos"]["gold_ood"])
    semilla = int(cfg["semilla"])
    interim = raiz / "data" / "interim"
    destino = raiz / "data" / "sampling" / f"gold_ood_{args.version}"

    pool = cargar_pool(interim)
    docs = pd.read_parquet(interim / "inventario_docs.parquet")
    conf = ids_confidenciales(docs)
    exigir_citables(pool, conf, donde="pool de gold_ood")
    nombres = docs.dropna(subset=["doc_id"]).drop_duplicates("doc_id").set_index("doc_id").nombre

    m = seleccionar(pool, n, args.tope, semilla)
    exigir_citables(m, conf, donde="muestra de gold_ood")
    assert (m.groupby("doc_id").size() <= args.tope).all()

    destino.mkdir(parents=True, exist_ok=True)
    m[["frag_id", "doc_id", "jerarquia", "texto"]].to_parquet(destino / "muestra.parquet")
    h = hash_muestra(m)
    manifiesto = {"version": args.version, "fase": "posterior_a_anotacion_piloto", "fecha": dt.datetime.now().isoformat(timespec="seconds"),
                  "config_hash": cfg["_hash"], "muestra_sha256": h, "tamaño": int(len(m)), "documentos": int(m.doc_id.nunique()),
                  "por_jerarquia": {k: int(v) for k, v in m.groupby("jerarquia").size().items()},
                  "advertencia_contaminacion": str(cfg["dominios"]["general"]["advertencia_contaminacion"]),
                  "nota": "No es para el piloto de acuerdo entre anotadores (ese usa el gold de telecom). No genera etiquetas."}
    (destino / "MANIFEST.json").write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False), encoding="utf-8")
    escribir_informe(raiz / "reports" / f"muestreo_gold_ood_{args.version}.md", cfg, pool, m, {"version": args.version, "objetivo": n, "tope": args.tope, "semilla": semilla}, nombres, h)
    print(f"gold_ood {args.version}: {len(m)} de {n} (tope {args.tope}/documento; {m.doc_id.nunique()} documentos; pool {len(pool)}) · sha256 {h[:16]} · FASE POSTERIOR, no para el piloto")


if __name__ == "__main__":
    main()
