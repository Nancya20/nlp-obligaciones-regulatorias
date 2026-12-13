"""Extracción de texto desde PDF con PyMuPDF y diagnóstico de capa de texto / codificación.

Se re-extrae desde el PDF oficial original (no se reutilizan fragmentos ya segmentados por otras fuentes: el 95 % de sus
chunks perdió las vocales acentuadas como U+FFFD y no es recuperable).

Una página necesita OCR solo si tiene POCO texto nativo Y una imagen que cubre buena parte de la página
(un escaneo). Una página corta con texto nativo (una nota final, una firma) no es una página sin texto.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
from pathlib import Path

import fitz  # PyMuPDF

_PUA = re.compile("[" + chr(0xE000) + "-" + chr(0xF8FF) + "]")   # caracteres de uso privado


def sha256_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def _letras(t: str) -> int:
    return sum(c.isalpha() for c in t)


def cobertura_imagen(pagina) -> float:
    """Fracción de la página que cubre su imagen más grande (un escaneo ≈ 1.0; un logotipo ≈ 0.01)."""
    area = pagina.rect.width * pagina.rect.height
    if area <= 0:
        return 0.0
    mejor = 0.0
    for info in pagina.get_image_info():
        b = fitz.Rect(info["bbox"]) & pagina.rect
        if not b.is_empty:
            mejor = max(mejor, (b.width * b.height) / area)
    return round(mejor, 3)


def necesita_ocr(letras: int, cobertura: float, cfg_ext: dict) -> bool:
    """Poco texto nativo y una imagen que ocupa la página: está escaneada."""
    return letras < cfg_ext["min_letras_pagina"] and cobertura >= cfg_ext["cobertura_imagen_escaneo"]


def extraer_pdf(ruta: Path, sha: str, cache_dir: Path) -> dict:
    """Texto por página y cobertura de imagen por página (cacheado por hash del archivo), o el error de apertura."""
    cache = cache_dir / f"{sha}.json.gz"
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as fh:
            res = json.load(fh)
        if "imagen_max" not in res and not res["error"]:          # cachés anteriores: se completa una sola vez
            try:
                with fitz.open(ruta) as doc:
                    res["imagen_max"] = [cobertura_imagen(p) for p in doc]
                with gzip.open(cache, "wt", encoding="utf-8") as fh:
                    json.dump(res, fh, ensure_ascii=False)
            except Exception:
                res["imagen_max"] = [0.0] * len(res["paginas"])
        return res
    res: dict = {"paginas": [], "imagen_max": [], "error": None, "cifrado": False}
    try:
        doc = fitz.open(ruta)
        res["cifrado"] = bool(doc.needs_pass)
        if doc.needs_pass:
            res["error"] = "cifrado_con_clave"
        else:
            res["paginas"] = [p.get_text("text") for p in doc]
            res["imagen_max"] = [cobertura_imagen(p) for p in doc]
        doc.close()
    except Exception as e:  # PDF corrupto, etc.: se registra y se sigue
        res["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache, "wt", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False)
    return res


def diagnostico(paginas: list[str], cfg_ext: dict, imagen_max: list[float] | None = None) -> dict:
    """Clasifica el documento según cuántas páginas están escaneadas (poco texto + imagen a página completa)."""
    n = len(paginas)
    letras_pag = [_letras(p) for p in paginas]
    cob = imagen_max if imagen_max and len(imagen_max) == n else [1.0] * n     # sin dato: criterio antiguo (solo texto)
    sin = sum(1 for x, c in zip(letras_pag, cob) if necesita_ocr(x, c, cfg_ext))
    con = n - sin
    total_chars = sum(len(p) for p in paginas)
    ratio = con / n if n else 0.0
    if n == 0:
        estado = "sin_texto"
    elif ratio >= cfg_ext["ratio_con_texto"]:
        estado = "con_texto"
    elif ratio < cfg_ext["ratio_sin_texto"]:
        estado = "sin_texto"
    else:
        estado = "parcial"
    texto = "".join(paginas)
    frac_ufffd = texto.count(chr(0xFFFD)) / total_chars if total_chars else 0.0
    frac_pua = len(_PUA.findall(texto)) / total_chars if total_chars else 0.0
    return {
        "n_paginas": n,
        "paginas_con_texto": con,
        "paginas_sin_texto": sin,
        "estado_texto": estado,               # con_texto | parcial | sin_texto (nativo)
        "requiere_ocr": sin > 0,              # hay al menos una página que solo se puede leer por OCR
        "n_caracteres": total_chars,
        "frac_ufffd": round(frac_ufffd, 6),
        "frac_pua": round(frac_pua, 6),
        "codificacion_sospechosa": (frac_ufffd + frac_pua) > cfg_ext["max_frac_ufffd"],
    }
