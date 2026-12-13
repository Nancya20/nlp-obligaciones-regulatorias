"""OCR de PDF escaneados con Tesseract (motor LSTM, español) — solo para los PDF que se autoricen.

Reglas del proyecto:
  - Cada página lleva `origen` (nativo | ocr) y, si es OCR, su confianza media (palabras, escala 0-100).
  - Cada documento lleva `texto_origen`: 'ocr' si alguna página se leyó por OCR, 'nativo' si no.
  - Un documento con confianza media por debajo del umbral NO se usa: se marca y se reporta.
  - NINGÚN fragmento con texto_origen = ocr entra al test gold sin revisión visual humana contra el PDF (un error
    "no podrá" -> "podrá" invierte la etiqueta deóntica). Ver src/guard.py::exigir_revision_visual.
  - Las palabras críticas (modales y negaciones) con confianza baja se listan aparte para acelerar esa revisión.

Uso:  python -m src.corpus.ocr [--alcance test]   (lee el inventario de la última corrida; idempotente por caché)
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import os
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

import fitz

from .extraccion import necesita_ocr

_CRITICAS = re.compile(r"^(?:no|podra|podran|deberia|debera|deberan|debe|deben|puede|pueden|prohibe|prohiben|prohibido|"
                       r"prohibida|prohibidos|obligado|obligada|obligados|obligatorio|permite|permiten|permitido|queda|quedan|sin)$")


def _norm(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", t.lower()) if unicodedata.category(c) != "Mn").strip(".,;:()«»\"“”")


def version_tesseract(exe: str) -> str:
    r = subprocess.run([exe, "--version"], capture_output=True, text=True)
    return (r.stdout or r.stderr).splitlines()[0].strip()


def parsear_tsv(tsv: str, umbral_critica: float) -> dict:
    """De la salida TSV de Tesseract: texto por líneas/párrafos, confianza media y palabras críticas dudosas."""
    palabras = []
    for fila in tsv.splitlines()[1:]:
        f = fila.split("\t")
        if len(f) < 12 or f[0] != "5" or not f[11].strip():
            continue
        conf = float(f[10])
        if conf < 0:
            continue
        palabras.append({"k": (int(f[2]), int(f[3]), int(f[4])), "w": int(f[5]), "conf": conf, "txt": f[11].strip()})
    palabras.sort(key=lambda w: (w["k"], w["w"]))
    lineas, previo = [], None
    for k in dict.fromkeys(w["k"] for w in palabras):
        if previo is not None and k[:2] != previo:
            lineas.append("")                                   # párrafo nuevo
        previo = k[:2]
        lineas.append(" ".join(w["txt"] for w in palabras if w["k"] == k))
    criticas = []
    for i, w in enumerate(palabras):
        modal = bool(_CRITICAS.match(_norm(w["txt"])))
        cifra = any(c.isdigit() for c in w["txt"])          # plazos, montos y números de norma también se confunden
        if (modal or cifra) and w["conf"] < umbral_critica:
            ctx = " ".join(x["txt"] for x in palabras[max(0, i - 4): i + 5])
            criticas.append({"palabra": w["txt"], "tipo": "modal/negación" if modal else "cifra", "conf": round(w["conf"], 1), "contexto": ctx})
    n = len(palabras)
    return {"texto": "\n".join(lineas), "n_palabras": n,
            "conf_media": round(sum(w["conf"] for w in palabras) / n, 2) if n else 0.0, "criticas": criticas}


def ocr_pagina(png: Path, exe: str, tessdata: Path, cfg: dict) -> dict:
    cmd = [exe, str(png), "stdout", "--tessdata-dir", str(tessdata), "-l", cfg["idioma"], "--oem", str(cfg["oem"]),
           "--psm", str(cfg["psm"]), "tsv"]
    for intento in range(3):           # un timeout (p. ej. equipo suspendido o saturado) no debe tirar abajo horas de OCR
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=300)
            break
        except subprocess.TimeoutExpired:
            if intento == 2:
                raise
    if r.returncode != 0:
        raise RuntimeError(f"tesseract falló: {r.stderr.decode('utf-8', errors='replace')[:200]}")
    return parsear_tsv(r.stdout.decode("utf-8", errors="replace"), cfg["umbral_confianza_palabra_critica"])


def rutas_ocr(cfg: dict) -> tuple[str, Path]:
    o = cfg["ocr"]
    raiz = cfg["_raiz"]
    exe = Path(os.environ.get("TESSERACT_CMD") or o["tesseract_exe"])          # la variable de entorno manda sobre config.yaml
    tess = Path(o["tessdata_dir"])
    return str(exe), (tess if tess.is_absolute() else raiz / tess)


def ocr_documento(ruta_pdf: Path, sha: str, paginas_nativas: list[str], imagen_max: list[float], cfg: dict, cache_dir: Path) -> dict:
    """OCR de las páginas ESCANEADAS (poco texto nativo + imagen a página completa). Incremental por caché de hash:
    las páginas ya leídas por OCR no se repiten; solo se agregan las que el criterio actual marca y faltan."""
    o, ext = cfg["ocr"], cfg["extraccion"]
    exe, tessdata = rutas_ocr(cfg)
    previo = cargar_cache(sha, cache_dir)
    previas = {p["n"]: p for p in previo["paginas"]} if previo else {}
    paginas, nuevas = [], 0
    with fitz.open(ruta_pdf) as doc, tempfile.TemporaryDirectory() as tmp:
        for i, nativa in enumerate(paginas_nativas):
            n = i + 1
            if previas.get(n, {}).get("origen") == "ocr":
                paginas.append(previas[n])
                continue
            cob = imagen_max[i] if i < len(imagen_max) else 1.0
            if not necesita_ocr(sum(c.isalpha() for c in nativa), cob, ext):
                paginas.append({"n": n, "origen": "nativo", "texto": nativa, "conf_media": None, "n_palabras": None, "criticas": []})
                continue
            png = Path(tmp) / f"p{n}.png"
            doc[i].get_pixmap(dpi=o["dpi"], colorspace=fitz.csGRAY).save(str(png))
            paginas.append({"n": n, "origen": "ocr", **ocr_pagina(png, exe, tessdata, o)})
            nuevas += 1
    if previo and nuevas == 0 and len(previo["paginas"]) == len(paginas):
        previo["paginas"] = paginas
        return previo
    ocr_p = [p for p in paginas if p["origen"] == "ocr"]
    palabras = sum(p["n_palabras"] for p in ocr_p)
    res = {"sha256": sha, "archivo": ruta_pdf.name, "motor": f"{version_tesseract(exe)} --oem {o['oem']} -l {o['idioma']} --psm {o['psm']} (dpi {o['dpi']})",
           "tessdata_sha256": hashlib.sha256((tessdata / f"{o['idioma']}.traineddata").read_bytes()).hexdigest(),
           "fecha": dt.datetime.now().isoformat(timespec="seconds"), "paginas": paginas, "n_paginas_ocr": len(ocr_p),
           "conf_media_doc": round(sum(p["conf_media"] * p["n_palabras"] for p in ocr_p) / palabras, 2) if palabras else 0.0}
    cache_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_dir / f"{sha}.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False)
    return res


def cargar_cache(sha: str, cache_dir: Path) -> dict | None:
    ruta = cache_dir / f"{sha}.json.gz"
    if not ruta.exists():
        return None
    with gzip.open(ruta, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def estado_ocr(res: dict | None, umbral_doc: float) -> str:
    if res is None:
        return "pendiente"
    if res.get("n_paginas_ocr", 1) == 0:
        return "no_requerido"          # todas las páginas tenían texto nativo suficiente
    return "aplicado" if res["conf_media_doc"] >= umbral_doc else "baja_confianza"


def fusionar(paginas_nativas: list[str], res: dict) -> tuple[list[str], list[str]]:
    """(texto por página, origen por página) usando el OCR donde la página nativa no tenía texto suficiente."""
    textos = [p["texto"] for p in res["paginas"]]
    origen = [p["origen"] for p in res["paginas"]]
    assert len(textos) == len(paginas_nativas)
    return textos, origen


def main():
    import pandas as pd

    from ..config import cargar
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--alcance", default="test", choices=["test"], help="solo los PDF que requieren OCR y caen en el periodo de test")
    ap.add_argument("--forzar", action="store_true", help="ignora la caché")
    ap.add_argument("--desde", default=None, help="fecha mínima de los PDF a leer; por defecto T2. Con 2025-01-01 se cubren "
                                                  "también los escenarios alternativos de T2 (2025-07-01 y 2025-01-01)")
    ap.add_argument("--incluir-sin-fecha", action="store_true", help="incluye también los PDF sin fecha ni año (hay que leerlos para poder fecharlos)")
    ap.add_argument("--dominios", default="telecom", help="dominios a leer (coma): telecom, competencia")
    ap.add_argument("--particion", default=None, help="k/n: procesa solo la parte k de n (para correr varios procesos en paralelo)")
    args = ap.parse_args()
    cfg = cargar()
    raiz = cfg["_raiz"]
    inv = pd.read_parquet(raiz / "data" / "interim" / "inventario_docs.parquet")
    desde = pd.Timestamp(args.desde) if args.desde else pd.Timestamp(cfg["splits"]["T2"])
    # la ventana usa el FIN del rango (hi_a): un documento de «solo año 2015» puede ser posterior al 2015-02-18
    en_ventana = inv.hi_a >= desde
    if args.incluir_sin_fecha:
        en_ventana |= inv.hi_a.isna()
    sel = inv[inv.dominio.isin(args.dominios.split(",")) & inv.doc_id.notna() & inv.requiere_ocr.fillna(False) & en_ventana]
    sufijo = ""
    if args.particion:                     # varios procesos en paralelo (cada uno con OMP_THREAD_LIMIT=1); reparto por páginas, de mayor a menor
        k, n = (int(x) for x in args.particion.split("/"))
        sel = sel.sort_values(["paginas_sin_texto", "nombre"], ascending=[False, True]).iloc[k::n]
        sufijo = f"_p{k}"
    print(f"PDF a leer por OCR (requieren OCR y con fecha o año >= {desde:%Y-%m-%d}{' o sin fecha' if args.incluir_sin_fecha else ''}): {len(sel)} · "
          f"páginas escaneadas: {int(sel.paginas_sin_texto.fillna(0).sum())}")
    from .extraccion import extraer_pdf
    cache_dir = raiz / "data" / "interim" / "ocr"
    filas, criticas = [], []
    for r in sel.sort_values("nombre").itertuples():
        ext = extraer_pdf(Path(r.ruta_absoluta), r.sha256, raiz / "data" / "interim" / "cache_extraccion")
        res = ocr_documento(Path(r.ruta_absoluta), r.sha256, ext["paginas"], ext["imagen_max"], cfg, cache_dir)
        est = estado_ocr(res, cfg["ocr"]["umbral_confianza_media_doc"])
        pp = [p for p in res["paginas"] if p["origen"] == "ocr"]
        filas.append({"doc_id": r.doc_id, "nombre": r.nombre, "paginas": len(res["paginas"]), "paginas_ocr": len(pp),
                      "conf_media_doc": res["conf_media_doc"], "conf_min_pagina": min((p["conf_media"] for p in pp), default=None),
                      "palabras_ocr": sum(p["n_palabras"] for p in pp), "estado_ocr": est, "texto_origen": "ocr" if pp else "nativo"})
        for p in pp:
            criticas += [{"doc_id": r.doc_id, "nombre": r.nombre, "pagina": p["n"], **c} for c in p["criticas"]]
        print(f"  {r.nombre[:58]:58s} {len(pp)}/{len(res['paginas'])} pág. OCR · conf {res['conf_media_doc']:.1f} · {est}", flush=True)
    rep = raiz / "reports"
    pd.DataFrame(filas).to_csv(rep / f"ocr_resumen{sufijo}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(criticas).to_csv(rep / f"ocr_palabras_criticas{sufijo}.csv", index=False, encoding="utf-8-sig")
    print(f"resumen -> reports/ocr_resumen{sufijo}.csv · palabras críticas dudosas -> reports/ocr_palabras_criticas{sufijo}.csv ({len(criticas)})")


if __name__ == "__main__":
    main()
