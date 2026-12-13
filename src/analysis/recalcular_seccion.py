"""Corrige la columna `seccion` de los fragmentos del corpus v2 con la frontera resolutiva (`src/segment/frontera.py`), SIN volver a segmentar.

Solo cambia `seccion`: los cortes (`char_start`, `char_end`), los `frag_id`, los splits y todas las demás columnas quedan idénticos (el script lo comprueba y se detiene si algo más cambia).
`considerandos` = todo lo anterior a la fórmula resolutiva; `dispositivo` desde la frontera; `anexo` no se toca; sin frontera reconocible (sin considerandos, o sin fórmula ni «Artículo 1») la sección queda como estaba.

Acceso a test (autorizado por la investigadora, 2026-11-09, con estas condiciones): lo hace solo el código; no imprime ni guarda texto; produce únicamente posiciones de la frontera por documento y conteos.
Cada corrida queda en `reports/test_access.log` con su propósito. Se hacen copias de seguridad de los tres parquet que llevan `seccion` y se registran sus huellas SHA-256 antes y después.

Uso:  python -m src.analysis.recalcular_seccion [--interim data/interim_v2] [--sin-escribir]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .. import guard
from ..segment.frontera import frontera_resolutiva

RAIZ = Path(__file__).resolve().parents[2]
PARQUETS = ("fragmentos.parquet", "candidatos_test_periodo.parquet", "pool_gold_telecom.parquet")


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def conteos(df: pd.DataFrame) -> dict:
    return {sp: d.seccion.value_counts().to_dict() for sp, d in df.groupby("split")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--interim", type=Path, default=RAIZ / "data" / "interim_v2")
    ap.add_argument("--sin-escribir", action="store_true", help="solo calcula y muestra los conteos agregados")
    a = ap.parse_args(argv)
    interim = a.interim
    guard.autorizar_test(f"{interim.name}: posicion de la frontera resolutiva por documento (solo posiciones y conteos; el codigo no imprime ni guarda texto)", "fase1_inventario")
    fr = pd.read_parquet(interim / "fragmentos.parquet")
    fronteras: dict[str, dict] = {}
    for doc in fr.doc_id.unique():
        texto = (interim / "textos" / f"{doc}.txt").read_text(encoding="utf-8")
        linea, char, criterio = frontera_resolutiva(texto)
        fronteras[doc] = {"linea": linea, "char": char, "criterio": criterio}
    char_f = fr.doc_id.map(lambda d: fronteras[d]["char"]).astype("float64")
    crit = fr.doc_id.map(lambda d: fronteras[d]["criterio"])
    nueva = fr.seccion.astype(object).copy()
    cambia = char_f.notna() & (fr.seccion != "anexo")
    nueva[cambia] = np.where(fr.char_start[cambia] < char_f[cambia], "considerandos", "dispositivo")
    nuevo = fr.copy()
    nuevo["seccion"] = nueva.astype(fr.seccion.dtype)
    # invariantes: nada más cambia
    assert nuevo.drop(columns="seccion").equals(fr.drop(columns="seccion")), "cambió algo distinto de seccion"
    resumen = {
        "fecha": dt.datetime.now().isoformat(timespec="seconds"),
        "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=RAIZ, capture_output=True, text=True).stdout.strip(),
        "documentos": len(fronteras), "documentos_con_frontera": sum(v["char"] is not None for v in fronteras.values()),
        "criterios": pd.Series([v["criterio"] for v in fronteras.values()]).fillna("sin_frontera").value_counts().to_dict(),
        "fragmentos": len(fr), "fragmentos_que_cambian_de_seccion": int((nuevo.seccion != fr.seccion).sum()),
        "conteos_por_split_antes": conteos(fr), "conteos_por_split_despues": conteos(nuevo),
    }
    por_split = fr.assign(tiene=char_f.notna()).groupby("split").apply(lambda d: pd.Series({"docs": d.doc_id.nunique(), "docs_sin_frontera": d[~d.tiene].doc_id.nunique()}), include_groups=False)
    resumen["documentos_sin_frontera_por_split"] = por_split.to_dict("index")
    print(json.dumps(resumen, ensure_ascii=False, indent=1, default=int))
    if a.sin_escribir:
        return 0
    huellas = {"antes": {}, "despues": {}}
    for nombre in PARQUETS:
        ruta = interim / nombre
        if not ruta.exists():
            continue
        huellas["antes"][nombre] = sha256(ruta)
        shutil.copyfile(ruta, interim / f"{ruta.stem}_antes_seccion_corregida.parquet")
    mapa = nuevo.set_index("frag_id").seccion
    nuevo.to_parquet(interim / "fragmentos.parquet")
    for nombre in PARQUETS[1:]:
        ruta = interim / nombre
        if ruta.exists():
            d = pd.read_parquet(ruta)
            if "seccion" in d and "frag_id" in d:
                d2 = d.copy()
                d2["seccion"] = d.frag_id.map(mapa).fillna(d.seccion).astype(d.seccion.dtype)
                assert d2.drop(columns="seccion").equals(d.drop(columns="seccion"))
                d2.to_parquet(ruta)
    for nombre in PARQUETS:
        if (interim / nombre).exists():
            huellas["despues"][nombre] = sha256(interim / nombre)
    pd.DataFrame({"frag_id": fr.frag_id, "doc_id": fr.doc_id, "split": fr.split, "seccion_anterior": fr.seccion, "seccion_nueva": nuevo.seccion,
                  "criterio_frontera": crit}).to_parquet(interim / "seccion_correccion.parquet")
    (interim / "fronteras_resolutivas.json").write_text(json.dumps(fronteras, ensure_ascii=False, indent=1), encoding="utf-8")
    (interim / "MANIFEST_seccion.json").write_text(json.dumps({**resumen, "huellas_sha256": huellas}, ensure_ascii=False, indent=1, default=int), encoding="utf-8")
    print("huellas:", json.dumps(huellas, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
