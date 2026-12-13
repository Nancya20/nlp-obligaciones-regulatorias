"""Regenera las columnas de jerarquía de `data/interim/inventario_docs.{parquet,csv}` con la regla de `src/corpus/metadatos.py`, sin repetir la extracción.

Aplica la regla («el nombre de una resolución de ARCOTEL prevalece sobre la denominación del texto») a las columnas ya guardadas
(`nombre`, `tipo_documento`, `jerarquia`, `jerarquia_origen`), que son exactamente las que usa la regla. Columnas resultantes:
  jerarquia_original   lo que fijó la lectura antes de la corrección (igual al `jerarquia` anterior);
  jerarquia_corregida  el valor final;
  jerarquia            se mantiene igual a `jerarquia_corregida` para los consumidores existentes;
  jerarquia_origen     de dónde salió el valor final (texto, nombre_archivo, subcarpeta, ninguna).
No re-muestrea nada y no toca fragmentos, dataset ni muestras. No lee texto.

  --control   no escribe: comprueba que reserializar el inventario actual reproduce los bytes del CSV (la regeneración no añade
              diferencias de formato) y cuenta lo que cambiaría.
  --aplicar   escribe parquet y CSV (copias previas `*.pre_fix_jerarquia`), exige que todas las demás columnas queden idénticas y
              registra las huellas en `data/interim/MANIFEST_fase1.json` (lista `regeneraciones`).

Uso: python -m src.analysis.regenerar_jerarquia_inventario --control | --aplicar
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

from .impacto_jerarquia_inventario import documentos_que_cambian

RAIZ = Path(__file__).resolve().parents[2]
INTERIM = RAIZ / "data" / "interim"


def sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def regenerar(inv: pd.DataFrame) -> pd.DataFrame:
    nuevo = inv.copy()
    cambian = documentos_que_cambian(inv).index
    nuevo["jerarquia_original"] = inv["jerarquia"]
    nuevo.loc[cambian, "jerarquia"] = "resolucion"
    nuevo.loc[cambian, "jerarquia_origen"] = "nombre_archivo"
    nuevo["jerarquia_corregida"] = nuevo["jerarquia"]
    return nuevo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--control", action="store_true")
    g.add_argument("--aplicar", action="store_true")
    ap.add_argument("--interim", type=Path, default=INTERIM)
    a = ap.parse_args()
    pq_ruta, csv_ruta = a.interim / "inventario_docs.parquet", a.interim / "inventario_docs.csv"
    inv = pd.read_parquet(pq_ruta)
    nuevo = regenerar(inv)
    cambian = nuevo.index[nuevo["jerarquia"].fillna("") != inv["jerarquia"].fillna("")]
    print(f"filas: {len(inv)} | cambian de jerarquia: {len(cambian)}")
    print(nuevo.loc[cambian].groupby("split").size().to_dict())
    resto = [c for c in inv.columns if c not in ("jerarquia", "jerarquia_origen")]
    assert nuevo[resto].equals(inv[resto]), "las demás columnas deben quedar idénticas"
    tmp = a.interim / "_control_inventario.csv"
    inv.to_csv(tmp, index=False, encoding="utf-8-sig")
    mismo_csv = tmp.read_bytes() == csv_ruta.read_bytes()
    tmp.unlink()
    print("reserializar el inventario actual reproduce el CSV byte a byte:", mismo_csv)
    if a.control:
        raise SystemExit(0 if mismo_csv else 1)
    if not mismo_csv:
        raise SystemExit("el CSV no se reproduce byte a byte: no se escribe nada")
    previas = [(r, r.with_name(r.name + ".pre_fix_jerarquia")) for r in (pq_ruta, csv_ruta)]
    if any(p.exists() for _, p in previas):
        raise SystemExit("ya existe una copia previa: no se sobrescribe")
    antes = {r.name: sha256(r) for r, _ in previas}
    for r, p in previas:
        shutil.copy2(r, p)
    nuevo.to_csv(csv_ruta, index=False, encoding="utf-8-sig")
    nuevo.to_parquet(pq_ruta)
    leido = pd.read_parquet(pq_ruta)
    assert leido[resto].equals(inv[resto]) and (leido["jerarquia"].fillna("") == nuevo["jerarquia"].fillna("")).all()
    despues = {r.name: sha256(r) for r, _ in previas}
    manifiesto = a.interim / "MANIFEST_fase1.json"
    if manifiesto.exists():
        m = json.loads(manifiesto.read_text(encoding="utf-8"))
        m.setdefault("regeneraciones", []).append({
            "fecha": dt.datetime.now().isoformat(timespec="seconds"), "archivo": "inventario_docs.{csv,parquet}",
            "columnas": ["jerarquia", "jerarquia_origen", "jerarquia_original", "jerarquia_corregida"],
            "motivo": "el nombre de una resolución de ARCOTEL prevalece sobre la denominación del texto (fix/jerarquia-inventario)",
            "sha256_anterior": antes, "sha256_nuevo": despues, "documentos_que_cambian": len(cambian)})
        m["salidas"]["inventario_docs.csv"] = despues["inventario_docs.csv"]
        manifiesto.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    for k in antes:
        print(f"{k}\n  anterior {antes[k]}\n  nuevo    {despues[k]}")


if __name__ == "__main__":
    main()
