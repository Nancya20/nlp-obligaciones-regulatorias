"""Regenera SOLO la columna `articulo` de `data/interim/fragmentos.parquet` con el segmentador vigente, sin repetir la extracción.

Los cortes no cambian con la corrección de rótulos y considerandos, así que cada fragmento existente se alinea con la oración del
texto limpio (`data/interim/textos/<doc_id>.txt`) que contiene su `char_start`: el `articulo` es constante dentro de un párrafo.
Se segmenta con un contador que nunca subdivide (solo se necesita el `articulo`, no los cortes por tokens).

Dos modos:
  --control   no escribe nada: comprueba que el segmentador vigente reproduce el `articulo` que YA tiene el parquet (debe ser 100 %).
              Se corre antes de aplicar la corrección, para validar el método de alineación.
  --aplicar   escribe el parquet nuevo (copia previa en `<archivo>.pre_fix_articulo`), exige que TODAS las demás columnas queden
              idénticas y registra la huella anterior y la nueva en `data/interim/MANIFEST_fase1.json` (lista `regeneraciones`).

No imprime texto de ningún documento. Procesa también los documentos del test (es una pasada programática igual que `run_fase1`) y
queda registrado con `autorizar_test(..., "fase1_inventario")` en reports/test_access.log.

Uso: python -m src.analysis.regenerar_articulo_fragmentos --control | --aplicar
"""
from __future__ import annotations

import argparse
import bisect
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..guard import autorizar_test
from ..segment.segmentador import segmentar

RAIZ = Path(__file__).resolve().parents[2]
RUTA = RAIZ / "data" / "interim" / "fragmentos.parquet"
MANIFEST = RAIZ / "data" / "interim" / "MANIFEST_fase1.json"


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def articulos_por_oracion(texto: str) -> tuple[list[int], list[int], list[str | None]]:
    frs = segmentar(texto, [], lambda t: 0, 512, 32)
    return [f["char_start"] for f in frs], [f["char_end"] for f in frs], [f["articulo"] for f in frs]


def alinear(doc_id: str, starts_old: list[int], dir_textos: Path):
    """`articulo` nuevo para cada fragmento existente del documento (None si no hay oración que lo contenga) y cuántos no alinean."""
    texto = (dir_textos / f"{doc_id}.txt").read_text(encoding="utf-8")
    ini, fin, art = articulos_por_oracion(texto)
    out, sin = [], 0
    for s in starts_old:
        i = bisect.bisect_right(ini, s) - 1
        if i >= 0 and s < fin[i]:
            out.append(art[i])
        else:
            out.append(None)
            sin += 1
    return out, sin


def calcular(tabla: pa.Table, dir_textos: Path):
    doc_ids = tabla.column("doc_id").to_pylist()
    starts = tabla.column("char_start").to_pylist()
    nuevo: list = [None] * len(doc_ids)
    sin_alinear, por_doc = 0, {}
    for i, d in enumerate(doc_ids):
        por_doc.setdefault(d, []).append(i)
    for d, idx in por_doc.items():
        vals, sin = alinear(d, [starts[i] for i in idx], dir_textos)
        sin_alinear += sin
        for i, v in zip(idx, vals):
            nuevo[i] = v
    return nuevo, sin_alinear


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--control", action="store_true")
    g.add_argument("--aplicar", action="store_true")
    ap.add_argument("--ruta", type=Path, default=RUTA)
    ap.add_argument("--textos", type=Path, default=RAIZ / "data" / "interim" / "textos")
    a = ap.parse_args()
    autorizar_test(f"{a.ruta.as_posix()} (regeneración de la columna articulo desde el texto limpio, sin imprimir texto)", "fase1_inventario")
    tabla = pq.read_table(a.ruta)
    viejo = tabla.column("articulo").to_pylist()
    nuevo, sin_alinear = calcular(tabla, a.textos)
    cambian = [i for i, (x, y) in enumerate(zip(viejo, nuevo)) if x != y and not (x in (None, "") and y in (None, ""))]
    splits = tabla.column("split").to_pylist()
    docs = tabla.column("doc_id").to_pylist()
    print(f"fragmentos: {len(viejo)} | sin oración que los contenga: {sin_alinear} | cambian de articulo: {len(cambian)}")
    por_split: dict = {}
    for i in cambian:
        por_split.setdefault(splits[i], set()).add(docs[i])
    tot_split = {}
    for i, s in enumerate(splits):
        tot_split[s] = tot_split.get(s, 0) + 1
    for s in sorted(tot_split, key=str):
        n = sum(1 for i in cambian if splits[i] == s)
        print(f"  {str(s):<12} fragmentos {tot_split[s]:>7} | cambian {n:>6} | documentos con cambios {len(por_split.get(s, ()))}")
    if a.control:
        ok = len(cambian) == 0 and sin_alinear == 0
        print("CONTROL:", "el método reproduce el articulo actual al 100 %" if ok else "NO reproduce el articulo actual: no aplicar")
        raise SystemExit(0 if ok else 1)
    if sin_alinear:
        raise SystemExit(f"{sin_alinear} fragmentos sin alinear: no se escribe nada")
    previa = a.ruta.with_name(a.ruta.name + ".pre_fix_articulo")
    if previa.exists():
        raise SystemExit(f"ya existe {previa}: no se sobrescribe la copia previa")
    antes = sha256(a.ruta)
    idx = tabla.schema.get_field_index("articulo")
    nueva = tabla.set_column(idx, tabla.schema.field(idx), pa.array(nuevo, type=tabla.schema.field(idx).type))
    assert nueva.drop(["articulo"]).equals(tabla.drop(["articulo"])), "las demás columnas deben quedar idénticas"
    shutil.copy2(a.ruta, previa)
    pq.write_table(nueva, a.ruta, compression="snappy")
    despues = sha256(a.ruta)
    leido = pq.read_table(a.ruta)
    assert leido.drop(["articulo"]).equals(tabla.drop(["articulo"])) and leido.column("articulo").to_pylist() == nuevo
    if MANIFEST.exists() and a.ruta == RUTA:
        m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        m.setdefault("regeneraciones", []).append({
            "fecha": dt.datetime.now().isoformat(timespec="seconds"), "archivo": "fragmentos.parquet", "columna": "articulo",
            "motivo": "rótulos sueltos y citas en considerandos (fix/segment-rotulos-y-considerandos)",
            "sha256_anterior": antes, "sha256_nuevo": despues, "fragmentos_que_cambian": len(cambian)})
        m["salidas"]["fragmentos.parquet"] = despues
        MANIFEST.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"huella anterior: {antes}\nhuella nueva:    {despues}\ncopia previa:    {previa}")


if __name__ == "__main__":
    main()
