"""Conjunto ampliado de fragmentos con seccion dispositiva confiable (criterio fijado en docs/decisiones/fiabilidad_metadato_seccion.md, antes de medir).

Grupo (a): existen A y B y coinciden en la seccion del fragmento.
Grupo (b): solo existe una de las dos fronteras y el fragmento esta en el lado dispositivo a >= 3000 caracteres y >= 5 fragmentos de ella.
Fuera: clases administrativo_interno y normativo_directorio; documentos sin ninguna frontera.

Acceso a test (autorizado): solo el codigo; no imprime ni guarda texto, solo posiciones, grupos y conteos. Cada corrida queda en reports/test_access.log.
Uso:  python -m src.analysis.seccion_confiable [--interim data/interim_v2]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .. import guard

RAIZ = Path(__file__).resolve().parents[2]
MIN_CARACTERES = 3000
MIN_FRAGMENTOS = 5
CLASES_FUERA = {"administrativo_interno", "normativo_directorio"}


def clasificar(interim: Path) -> pd.DataFrame:
    f = pd.read_parquet(interim / "fragmentos.parquet", columns=["frag_id", "doc_id", "split", "candidato", "seccion", "jerarquia", "clase_acto", "pool_gold", "char_start"])
    ab = pd.read_parquet(interim / "seccion_AB_por_fragmento.parquet", columns=["frag_id", "A", "B", "confiable"])
    d = f.merge(ab, on="frag_id")
    d = d[d.seccion.isin(["dispositivo", "anexo"]) & ~d.clase_acto.isin(CLASES_FUERA)].copy()
    d["F"] = d.A.where(d.A.notna(), d.B)  # la unica frontera disponible
    una = d.A.notna() ^ d.B.notna()
    d = d.sort_values(["doc_id", "char_start"])
    despues = d.char_start >= d.F
    d["n_despues"] = despues.groupby(d.doc_id).cumsum()
    d["lejos"] = una & despues & ((d.char_start - d.F) >= MIN_CARACTERES) & (d.n_despues > MIN_FRAGMENTOS)
    d["grupo"] = pd.NA
    d.loc[d.confiable, "grupo"] = "a"
    d.loc[~d.confiable & d.lejos, "grupo"] = "b"
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--interim", type=Path, default=RAIZ / "data" / "interim_v2")
    a = ap.parse_args(argv)
    guard.autorizar_test(f"{a.interim.name}: conjunto ampliado de seccion confiable (A∩B o una frontera y lejos de ella); solo posiciones, grupos y conteos, sin texto", "fase1_inventario")
    d = clasificar(a.interim)
    d[["frag_id", "doc_id", "split", "grupo"]].dropna(subset=["grupo"]).to_parquet(a.interim / "seccion_confiable.parquet", index=False)
    salida = {"umbral": {"min_caracteres": MIN_CARACTERES, "min_fragmentos": MIN_FRAGMENTOS}, "recuperacion": {}}
    for nombre, g in (("pool_gold", d[(d.pool_gold == True) & d.candidato.astype(bool)]), ("train", d[(d.split == "train") & d.candidato.astype(bool)])):
        t = g.groupby(g.jerarquia.fillna("NA")).agg(n=("frag_id", "size"), a=("grupo", lambda s: int((s == "a").sum())), b=("grupo", lambda s: int((s == "b").sum())))
        t["recuperado_%"] = (100 * (t.a + t.b) / t.n).round(1)
        t["solo_AyB_%"] = (100 * t.a / t.n).round(1)
        salida["recuperacion"][nombre] = {"n": int(len(g)), "a": int((g.grupo == "a").sum()), "b": int((g.grupo == "b").sum()), "por_jerarquia": t.reset_index().to_dict("records")}
        print("==", nombre, "n =", len(g), "| a:", int((g.grupo == "a").sum()), "| b:", int((g.grupo == "b").sum()))
        print(t.sort_values("n", ascending=False).to_string())
    (a.interim / "seccion_confiable.json").write_text(json.dumps(salida, ensure_ascii=False, indent=1, default=int), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
