"""Impacto de la regla «el nombre de archivo de una resolución de ARCOTEL prevalece sobre la denominación del texto» (`src/corpus/metadatos.py`).

No regenera nada: aplica la misma expresión y las mismas condiciones a las columnas ya guardadas del inventario
(`nombre`, `tipo_documento`, `jerarquia`, `jerarquia_origen`, `split`) y cuenta qué documentos cambiarían. No lee texto ni la columna
`texto` de ningún archivo; para el dataset solo lee `doc_id` de los splits no protegidos.

Uso: python -m src.analysis.impacto_jerarquia_inventario [--salida experiments/segmentacion/impacto_jerarquia_inventario.csv]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ..corpus.metadatos import _RE_NOMBRE_RESOLUCION_ARCOTEL, _may

RAIZ = Path(__file__).resolve().parents[2]
SPLITS_DATASET_NO_PROTEGIDOS = ("train", "validation", "aux_train", "no_temporal")


def documentos_que_cambian(inv: pd.DataFrame) -> pd.DataFrame:
    """Documentos del inventario cuya `jerarquia` pasaría a `resolucion`, con el valor que hoy fijó el texto."""
    d = inv[inv["doc_id"].notna()].copy()
    marca = d["nombre"].fillna("").map(lambda n: bool(_RE_NOMBRE_RESOLUCION_ARCOTEL.search(_may(n))))
    cambia = marca & (d["tipo_documento"] == "norma") & (d["jerarquia_origen"] == "texto") & (d["jerarquia"] != "resolucion")
    out = d[cambia].copy()
    out["jerarquia_nueva"] = "resolucion"
    return out


def filas_dataset(doc_ids: set[str], carpeta: Path) -> dict[str, int]:
    """Filas por split del dataset que pertenecen a esos documentos (solo la clave `doc_id`)."""
    cuenta = {}
    for split in SPLITS_DATASET_NO_PROTEGIDOS:
        ruta = carpeta / f"{split}.jsonl"
        if ruta.exists():
            cuenta[split] = sum(1 for ln in ruta.read_text(encoding="utf-8").splitlines()
                                if ln.strip() and json.loads(ln)["doc_id"] in doc_ids)
    return cuenta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--salida", type=Path, default=RAIZ / "experiments" / "segmentacion" / "impacto_jerarquia_inventario.csv")
    a = ap.parse_args()
    inv = pd.read_parquet(RAIZ / "data" / "interim" / "inventario_docs.parquet")
    x = documentos_que_cambian(inv)
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    x[["doc_id", "split", "dominio", "nombre", "jerarquia", "jerarquia_nueva", "forma_acto", "origen", "n_fragmentos", "n_candidatos"]] \
        .to_csv(a.salida, index=False, encoding="utf-8")
    print(f"documentos que cambian: {len(x)} de {int(inv['doc_id'].notna().sum())}")
    print("por split:", x.groupby("split").size().to_dict())
    print("por valor actual (texto) -> nuevo:", x.groupby("jerarquia").size().to_dict(), "-> resolucion")
    print("fragmentos / candidatos afectados por split:")
    print(x.groupby("split")[["n_fragmentos", "n_candidatos"]].sum().astype(int).to_string())
    print("forma_acto que ya tienen hoy:", x.groupby("forma_acto").size().to_dict())
    print("filas del dataset_v1 afectadas (splits no protegidos):", filas_dataset(set(x.doc_id), RAIZ / "data" / "dataset" / "dataset_v1"))


if __name__ == "__main__":
    main()
