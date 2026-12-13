#!/usr/bin/env python3
"""Inventario PÚBLICO de documentos del corpus: id, URL oficial, fecha y SHA-256. Solo metadatos de `inventario_docs.parquet` (no abre texto de ningún documento).

Incluye únicamente documentos con URL oficial pública verificable (sitio de ARCOTEL o Registro Oficial). Excluye todo lo que viene de documentación local (incluidos los archivos
que no son PDF), todo documento marcado como confidencial y todo documento sin URL pública o sin huella. No lleva columna de partición. Cada documento sale una vez
(el inventario registra algunos PDF en varias rutas).

Uso:  python tools/generar_inventario_publico.py [--inventario RUTA.parquet] [--salida inventario/inventario_documentos_publicos.csv]
Imprime solo conteos (filas incluidas y excluidas por motivo).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
FUENTES_PUBLICAS = {"scraping_arcotel": "ARCOTEL (arcotel.gob.ec)", "registro_oficial": "Registro Oficial"}


def construir(inv: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(inventario público, conteo de filas del inventario excluidas por motivo, en orden de prioridad)."""
    inv = inv.copy()
    motivo = pd.Series("", index=inv.index)
    motivo[(motivo == "") & (inv["origen"] == "documentacion_local")] = "documentación local (sin URL oficial)"
    motivo[(motivo == "") & inv["confidencial"].fillna(False).astype(bool)] = "marcado como confidencial"
    motivo[(motivo == "") & ~inv["origen"].isin(FUENTES_PUBLICAS)] = "fuente no pública"
    motivo[(motivo == "") & inv["man_url"].isna()] = "sin URL pública"
    motivo[(motivo == "") & inv["sha256"].isna()] = "sin huella (no es PDF o no se procesó)"
    ok = inv[motivo == ""].copy()
    duplicadas = int(ok.duplicated(subset=["doc_id"]).sum())
    ok = ok.drop_duplicates(subset=["doc_id"], keep="first")
    fecha = pd.to_datetime(ok["fecha_efectiva"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
    out = pd.DataFrame({"doc_id": ok["doc_id"], "fuente": ok["origen"].map(FUENTES_PUBLICAS), "url": ok["man_url"].str.replace("http://", "https://", regex=False),
                        "fecha": fecha, "sha256": ok["sha256"].str.lower()}).sort_values("doc_id").reset_index(drop=True)
    conteo = {"filas_del_inventario": len(inv), "documentos_en_el_inventario_publico": len(out), "filas_repetidas_del_mismo_documento": duplicadas,
              **{f"excluidas: {k}": int(v) for k, v in motivo[motivo != ""].value_counts().items()}}
    return out, conteo


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inventario", type=Path, default=RAIZ / "data" / "interim_v2" / "inventario_docs.parquet")
    ap.add_argument("--salida", type=Path, default=RAIZ / "inventario" / "inventario_documentos_publicos.csv")
    a = ap.parse_args(argv)
    cols = ["doc_id", "origen", "man_url", "sha256", "fecha_efectiva", "confidencial"]
    out, conteo = construir(pd.read_parquet(a.inventario, columns=cols))
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.salida, index=False, lineterminator="\n")
    for k, v in conteo.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
