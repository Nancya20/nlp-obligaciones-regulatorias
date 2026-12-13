"""Adaptador de Docling (MIT) al mismo árbol jerárquico, para compararlo con el extractor actual.

Docling NO es dependencia del proyecto (no está en requirements.txt): se instala solo en un entorno aislado
(`experiments/docling/venv`) y este módulo importa `docling` de forma perezosa, únicamente en `convertir_pdf`.
`items_a_texto` es función pura sobre objetos con `.label`, `.text`, `.marker` y `.prov[0].page_no`, por eso se prueba
sin tener Docling instalado.

Comparación justa: el texto de Docling pasa por EL MISMO parser jerárquico (`parser.construir_arbol`) que el texto
del extractor actual. Así la diferencia medida es de extracción (orden de lectura, unión de líneas, encabezados y
pies, listas), no del parser. Los offsets de Docling viven en SU texto, no en el texto limpio del proyecto; por eso
contra la referencia solo se compara estructura (nivel, ruta, padre), no comienzos.

Los OCR se desactivan: la lista de 20 documentos es de PDF nativos. Las tablas se cuentan y no se vuelcan al texto.
"""
from __future__ import annotations

import time
from pathlib import Path

_OMITIR = {"page_header", "page_footer", "picture", "table", "caption", "formula", "code"}


def _etiqueta(item) -> str:
    lab = getattr(item, "label", "")
    return str(getattr(lab, "value", lab)).lower()


def _pagina(item) -> int | None:
    prov = getattr(item, "prov", None) or []
    return getattr(prov[0], "page_no", None) if prov else None


def items_a_texto(items) -> tuple[str, list[dict], dict]:
    """(texto con una línea por ítem, mapa de páginas por línea, conteos). Orden = orden de lectura de Docling."""
    lineas, mapa = [], []
    conteo = {"items": 0, "omitidos_encabezado_pie": 0, "tablas": 0, "otros_omitidos": 0, "omitidos_por_etiqueta": {}}
    for it in items:
        conteo["items"] += 1
        lab = _etiqueta(it)
        if lab in ("page_header", "page_footer"):
            conteo["omitidos_encabezado_pie"] += 1
            continue
        if lab == "table":
            conteo["tablas"] += 1
            continue
        if lab in _OMITIR:
            conteo["otros_omitidos"] += 1
            conteo["omitidos_por_etiqueta"][lab] = conteo["omitidos_por_etiqueta"].get(lab, 0) + 1
            continue
        txt = " ".join(str(getattr(it, "text", "") or "").split())
        if not txt:
            continue
        marcador = str(getattr(it, "marker", "") or "").strip()
        if lab == "list_item" and marcador and not txt.startswith(marcador):
            txt = f"{marcador} {txt}"
        lineas.append(txt)
        mapa.append({"pagina": _pagina(it)})
    return "\n".join(lineas), mapa, conteo


def crear_convertidor(*, tablas: bool = True) -> tuple[object, float]:
    """(DocumentConverter sin OCR, segundos de creación). Se crea UNA vez y se reutiliza: la creación y la primera
    conversión cargan/descargan los modelos, costo que se reporta aparte del tiempo por página."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    t0 = time.perf_counter()
    opts = PdfPipelineOptions(do_ocr=False, do_table_structure=tablas)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    return conv, time.perf_counter() - t0


def convertir_pdf(ruta: Path, *, convertidor, segundos_carga: float = 0.0) -> tuple[str, list[dict], dict]:
    """Convierte un PDF con un convertidor ya creado y devuelve (texto, mapa_paginas, meta) con tiempos y conteos."""
    t_carga = segundos_carga
    t0 = time.perf_counter()
    res = convertidor.convert(str(ruta))
    seg = time.perf_counter() - t0
    doc = res.document
    texto, mapa, cuenta = items_a_texto(it for it, _ in doc.iterate_items())
    n_pag = len(getattr(doc, "pages", {}) or {})
    meta = {"segundos_conversion": round(seg, 3), "segundos_carga_modelos": round(t_carga, 3), "n_paginas": n_pag,
            "segundos_por_pagina": round(seg / n_pag, 3) if n_pag else None, **cuenta}
    return texto, mapa, meta
