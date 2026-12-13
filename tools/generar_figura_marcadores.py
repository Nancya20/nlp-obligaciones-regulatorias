#!/usr/bin/env python3
"""Regenera la figura de marcadores deónticos de la tesis (`tesis/figuras/marcadores_deonticos.png`) con una sola serie, la del corpus v2, y deja sus cifras en
`tesis/resultados/marcadores_deonticos_v2.json`.

Datos: SOLO las particiones de entrenamiento y validación del corpus v2 (`data/interim_v2/fragmentos.parquet`, columna `split` en {train, val}). El parquet se lee con
`filters=[("split", "in", ["train", "val"])]`: el test, el piloto y el gold ni se cargan en memoria (y se comprueba después). Ningún texto de esas particiones se guarda: solo
conteos agregados. Palabras = suma de `n_palabras` de los fragmentos; marcadores = conteo por expresión regular sobre el texto del fragmento (las mismas expresiones del EDA de octubre).

Uso:  python tools/generar_figura_marcadores.py [--datos RUTA_DEL_REPO_CON_data/]
Actualiza también `tesis/figuras/ORIGEN.json` (huella y estado de la figura).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PNG = RAIZ / "tesis" / "figuras" / "marcadores_deonticos.png"
JSON_SALIDA = RAIZ / "tesis" / "resultados" / "marcadores_deonticos_v2.json"
ORIGEN = RAIZ / "tesis" / "figuras" / "ORIGEN.json"
MARCADORES = {                                   # las expresiones del EDA de octubre
    "debera": r"\bdeber[aá]n?\b",
    "debe": r"\bdebe[nr]?\b",
    "podra": r"\bpodr[aá]n?\b",
    "se_prohibe": r"\bse\s+proh[ií]be[n]?\b",
    "no_podra": r"\bno\s+podr[aá]n?\b",
}
SPLITS = ["train", "val"]


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datos", default=str(RAIZ))
    a = ap.parse_args(argv)
    parquet = Path(a.datos) / "data" / "interim_v2" / "fragmentos.parquet"
    import sys
    sys.path.insert(0, str(RAIZ))
    from src.lectura_segura import leer_fragmentos                  # API segura: filtra por split AL LEER (solo train, val y aux_train) y exige columnas explícitas
    f = leer_fragmentos(parquet, SPLITS, ["texto", "n_palabras", "doc_id", "confidencial"])   # el test, el piloto y el gold no se cargan
    assert set(f["split"].unique()) <= set(SPLITS), "se cargó una partición que no es train ni val"
    n_conf = int(f["confidencial"].fillna(False).sum())
    f = f[~f["confidencial"].fillna(False)]
    patrones = {k: re.compile(v, re.IGNORECASE) for k, v in MARCADORES.items()}
    cuentas = {k: int(sum(len(p.findall(t)) for t in f["texto"])) for k, p in patrones.items()}
    palabras = int(f["n_palabras"].sum())
    por_mil = {k: round(1000 * v / palabras, 3) for k, v in cuentas.items()}
    out = {
        "fuente": "data/interim_v2/fragmentos.parquet (corpus v2), solo particiones train y val, leído con filtro por split; sin prueba, piloto ni gold",
        "sha256_fragmentos_parquet": sha256(parquet),
        "particiones": SPLITS,
        "fragmentos": {s: int((f["split"] == s).sum()) for s in SPLITS},
        "documentos": {s: int(f.loc[f["split"] == s, "doc_id"].nunique()) for s in SPLITS},
        "fragmentos_confidenciales_excluidos": n_conf,
        "palabras": palabras,
        "expresiones": MARCADORES,
        "conteos": cuentas,
        "por_1000_palabras": por_mil,
    }
    JSON_SALIDA.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    # figura: una sola serie
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=150)
    ax.bar(list(por_mil), list(por_mil.values()), color="#2a6f97")
    ax.set_ylabel("Ocurrencias por 1000 palabras")
    ax.set_title("Frecuencia de marcadores deónticos por cada 1000 palabras", fontsize=11, fontweight="bold")
    for i, v in enumerate(por_mil.values()):
        ax.text(i, v, f"{v:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=8)
    fig.text(0.01, 0.01, "Fuente: corpus v2, particiones de entrenamiento y validación (marcadores_deonticos_v2.json); conteo por expresión regular", fontsize=6.5, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(PNG)
    plt.close(fig)
    # ORIGEN.json
    o = json.loads(ORIGEN.read_text(encoding="utf-8"))
    o["figuras"]["marcadores_deonticos.png"] = {
        "generada_con": "tools/generar_figura_marcadores.py",
        "datos": "tesis/resultados/marcadores_deonticos_v2.json",
        "sha256": sha256(PNG), "bytes": PNG.stat().st_size,
        "corpus": "v2 (particiones train y val; sin prueba, piloto ni gold)",
        "sha256_datos": sha256(JSON_SALIDA),
        "estado": "REGENERADA el 2026-11-17 con el corpus v2, solo train y val; sigue PRELIMINAR hasta la revisión final",
    }
    ORIGEN.write_text(json.dumps(o, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"fragmentos": out["fragmentos"], "documentos": out["documentos"], "palabras": palabras, "por_1000_palabras": por_mil, "confidenciales_excluidos": n_conf}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
