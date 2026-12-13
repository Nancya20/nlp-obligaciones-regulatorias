"""Descripción de los archivos no PDF excluidos del corpus (alimenta reports/descartados.csv).

Criterio de exclusión (para el protocolo y ante el tribunal): se incluyen solo documentos en PDF, por ser el
formato de publicación oficial; los archivos en formatos editables se excluyen porque no puede verificarse que
correspondan al texto publicado. Ningún archivo se borra ni se ignora en silencio: todos quedan registrados.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

CRITERIO = ("Se incluyen solo documentos en PDF, por ser el formato de publicación oficial; los archivos en formatos "
            "editables se excluyen porque no puede verificarse que correspondan al texto publicado.")

_ALERTA = re.compile(r"ARCOTEL[-\s]*(?:[A-Z0-9]+-)*20(?:25|26)|20(?:25|26)[-\s]*(?:00)?XX|XX-XX-ARCOTEL-20(?:25|26)", re.I)


def _texto_docx(ruta: Path) -> str:
    import docx
    doc = docx.Document(str(ruta))
    partes = [p.text for p in doc.paragraphs if p.text.strip()]
    for t in doc.tables[:2]:
        for fila in t.rows[:3]:
            partes.append(" | ".join(c.text.strip() for c in fila.cells))
    return "\n".join(partes)


_GIT_ANTIWORD = Path(r"C:\Program Files\Git\mingw64\bin\antiword.exe")       # antiword viene con Git para Windows
_GIT_ANTIWORD_HOME = Path(r"C:\Program Files\Git\mingw64\share\antiword")


def _texto_doc(ruta: Path) -> str:
    exe = shutil.which("antiword") or (str(_GIT_ANTIWORD) if _GIT_ANTIWORD.exists() else None)
    if not exe:
        raise RuntimeError("antiword no disponible")
    env = dict(os.environ)
    if _GIT_ANTIWORD_HOME.is_dir():
        env.setdefault("ANTIWORDHOME", str(_GIT_ANTIWORD_HOME))
    for args in ([exe, "-m", "UTF-8.txt", str(ruta)], [exe, str(ruta)]):
        r = subprocess.run(args, capture_output=True, timeout=60, env=env)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.decode("utf-8", errors="replace")
    return ""


def _describir_hoja(ruta: Path) -> str:
    if ruta.suffix.lower() == ".xlsx":
        import openpyxl
        wb = openpyxl.load_workbook(ruta, read_only=True, data_only=True)
        nombres = wb.sheetnames
        primera = next((str(c) for fila in wb[nombres[0]].iter_rows(values_only=True, max_row=15) for c in fila if c), "")
    else:
        import xlrd
        wb = xlrd.open_workbook(str(ruta))
        nombres = wb.sheet_names()
        primera = next((str(c) for r in range(min(wb.sheet_by_index(0).nrows, 15)) for c in wb.sheet_by_index(0).row_values(r) if c), "")
    return f"hoja de cálculo ({len(nombres)} hoja(s): {', '.join(nombres[:4])}); primera celda: {' '.join(primera.split())[:70]}"


def _describir_rar(ruta: Path) -> str:
    datos = ruta.read_bytes()
    nombres = []
    for cod in ("utf-8", "cp1252"):
        txt = datos.decode(cod, errors="ignore")
        nombres = re.findall(r"[\w\-\. ()ÁÉÍÓÚÑáéíóúñ]{4,80}\.(?:pdf|docx?|xlsx?|txt|jpe?g|png)", txt, re.I)
        if nombres:
            break
    vistos = list(dict.fromkeys(n.strip() for n in nombres))[:5]
    return "archivo .rar (sin herramienta local para listarlo)" + (f"; nombres detectados: {', '.join(vistos)}" if vistos else "")


def describir(ruta: Path) -> tuple[str, str]:
    """(observacion, alerta). alerta != '' si parece una resolución o borrador de ARCOTEL de 2025-2026."""
    ext = ruta.suffix.lower()
    try:
        if ext == ".docx":
            texto = _texto_docx(ruta)
        elif ext == ".doc":
            texto = _texto_doc(ruta)
        elif ext in (".xls", ".xlsx"):
            return _describir_hoja(ruta), ""
        elif ext == ".zip":
            return "zip con: " + ", ".join(zipfile.ZipFile(ruta).namelist()[:6]), ""
        elif ext == ".rar":
            return _describir_rar(ruta), ""
        elif ext == ".log":
            return ("archivo vacío (0 bytes)" if ruta.stat().st_size == 0 else "registro de texto"), ""
        else:
            return "", ""
    except Exception as e:
        return f"no se pudo leer ({type(e).__name__})", ""
    lineas = [" ".join(ln.split()) for ln in texto.split("\n") if len(ln.strip()) > 6][:2]
    obs = " / ".join(lineas)[:150]
    alerta = ""
    cab = texto[:700]
    if re.search(r"RESOLUCI", cab, re.I) and re.search("ARCOTEL", cab, re.I) and _ALERTA.search(cab):
        alerta = "posible resolución ARCOTEL 2025-2026" + (" (borrador: número sin asignar)" if re.search(r"XX", cab) else "")
    return obs, alerta
