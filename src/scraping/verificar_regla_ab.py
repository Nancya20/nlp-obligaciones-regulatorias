"""Verificación de la regla A/B del subconjunto posterior al corte (`subconjunto_post_corte_PROPUESTA.md` §4): SOLO CONTEO, con señales estructurales.

Regla (decidida por la investigadora, 2026-11-09): al 2026-11-16, si hay AL MENOS 5 normas nuevas con texto completo y parte dispositiva, publicadas por ARCOTEL y con
expedición posterior al corte, se ejecuta la Opción A; si no, la B. Aquí se cuentan, de los PDF que la investigadora descargó a mano con `recoleccion_semanal --descargar`,
las normas que cumplen los cuatro criterios:

  1. TEXTO NATIVO: casi todas las páginas traen texto extraíble (no son imágenes escaneadas) y el documento tiene un mínimo de caracteres.
  2. NO ES UN EXTRACTO: ni el título del manifiesto ni el encabezado del documento dicen «extracto», y el documento tiene considerandos o un largo propio de una norma completa.
  3. CON PARTE DISPOSITIVA: hay una fórmula resolutiva («resuelve», «expide», «dispone») seguida de artículos numerados u ordinales, o al menos dos artículos numerados.
  4. EXPEDICIÓN POSTERIOR AL CORTE: la fecha de expedición se lee del cierre del documento («Dado en…», «Quito, D.M., …» o la última fecha larga del final) y es posterior a la fecha de corte.
     Si no se puede leer, el documento NO cuenta en el conteo estricto; se informa aparte cuántos cumplirían usando la fecha de subida al sitio (indicador, no regla).

Qué hace y qué no:
  - Lee solo los PDF listados en `data/post_corte/manifiesto.jsonl` (descargas manuales de normas NUEVAS de ARCOTEL, fuera del corpus). No usa red, no descarga nada, no toca el Registro Oficial,
    ni `fragmentos.parquet`, splits, test ni gold, ni `src.guard`.
  - El texto se procesa en memoria con expresiones regulares y se descarta: el informe guarda solo números (páginas, caracteres, artículos), booleanos, la fecha de expedición leída y
    el título y la URL del manifiesto (metadatos públicos). Ningún fragmento de texto del documento va al informe.

Uso:  python -m src.scraping.verificar_regla_ab [--fecha-corte AAAA-MM-DD] [--minimo 5] [--salida data/post_corte]
Salida: informe `verificacion_regla_ab/AAAA-MM-DD.json` y `.md` dentro de la carpeta de salida. Código 0 siempre que se pueda calcular; 2 si no hay fecha de corte.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from pathlib import Path

from ..config import cargar
from .recoleccion_semanal import SinFechaDeCorte, fecha_corte_aprobada

MIN_CARACTERES = 1500
MIN_CARACTERES_POR_PAGINA = 150
FRACCION_PAGINAS_CON_TEXTO = 0.9
LARGO_MINIMO_DE_NORMA = 2500
UMBRAL_REGLA = 5
MESES = {"enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6, "julio": 7, "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12}
_FECHA_LARGA = re.compile(r"(\d{1,2})\s+de\s+(" + "|".join(MESES) + r")\s+(?:de|del)\s+(\d{4})", re.IGNORECASE)
_FORMULA_FECHA = re.compile(r"(dado\s+en|quito\s*,?\s*(?:d\.?\s*m\.?)?)", re.IGNORECASE)
_RESUELVE = re.compile(r"\b(resuelve|resuelven|expide|expiden|dispone|disponen|acuerda|acuerdan)\b\s*:?", re.IGNORECASE)
_ARTICULO = re.compile(r"(?m)^\s*(?:art(?:\.|[ií]culo)\s*(?:\d+|[ú\w]+)\b)", re.IGNORECASE)
_ORDINAL = re.compile(r"(?m)^\s*(?:primero|segundo|tercero|cuarto|quinto|sexto|s[eé]ptimo|octavo|noveno|d[eé]cimo|[úu]nico)\s*[.:\-–—]", re.IGNORECASE)
_CONSIDERANDO = re.compile(r"\bconsiderando\b|\bvistos?\b\s*:|\bque\s*,", re.IGNORECASE)
_EXTRACTO = re.compile(r"\bextracto\b", re.IGNORECASE)


def fecha_larga(m: re.Match) -> dt.date | None:
    try:
        return dt.date(int(m.group(3)), MESES[m.group(2).lower()], int(m.group(1)))
    except ValueError:
        return None


def fecha_de_expedicion(texto: str) -> tuple[dt.date | None, str]:
    """(fecha, de dónde salió). Preferencia: una fecha larga pegada a «Dado en» o «Quito, D.M.»; si no, la última fecha larga de los últimos 1 500 caracteres; si no, ninguna."""
    candidatas = [(m.start(), fecha_larga(m)) for m in _FECHA_LARGA.finditer(texto)]
    candidatas = [(p, f) for p, f in candidatas if f is not None]
    for f_m in _FORMULA_FECHA.finditer(texto):
        cerca = [f for p, f in candidatas if 0 <= p - f_m.end() <= 120]
        if cerca:
            return cerca[0], "fórmula «Dado en» o «Quito, D.M.»"
    finales = [f for p, f in candidatas if p >= max(0, len(texto) - 1500)]
    if finales:
        return finales[-1], "cierre del documento"
    return None, "ninguna"


def analizar_texto(paginas: list[str], titulo: str, corte: dt.date, fecha_sitio: str | None = None) -> dict:
    """Señales estructurales de un documento ya extraído (lista de textos por página). Devuelve SOLO números, booleanos y la fecha leída; nunca fragmentos de texto."""
    texto = "\n".join(paginas)
    n_pag = len(paginas)
    pag_con_texto = sum(1 for p in paginas if len(p.strip()) >= MIN_CARACTERES_POR_PAGINA)
    n_car = len(texto.strip())
    nativo = n_pag > 0 and n_car >= MIN_CARACTERES and pag_con_texto / n_pag >= FRACCION_PAGINAS_CON_TEXTO
    encabezado = texto[:800]
    marca_extracto = bool(_EXTRACTO.search(titulo or "")) or bool(_EXTRACTO.search(encabezado))
    tiene_considerandos = bool(_CONSIDERANDO.search(texto))
    no_extracto = nativo and not marca_extracto and (tiene_considerandos or n_car >= LARGO_MINIMO_DE_NORMA)
    n_art = len(_ARTICULO.findall(texto))
    n_ord = len(_ORDINAL.findall(texto))
    formula = _RESUELVE.search(texto)
    tras_formula = texto[formula.end():] if formula else ""
    dispositiva = bool(formula and (_ARTICULO.search(tras_formula) or _ORDINAL.search(tras_formula))) or n_art >= 2
    expedicion, origen = fecha_de_expedicion(texto)
    posterior = bool(expedicion and expedicion > corte)
    sitio_posterior = bool(fecha_sitio and dt.date.fromisoformat(fecha_sitio[:10]) > corte)
    cumple = nativo and no_extracto and dispositiva and posterior
    return {"paginas": n_pag, "paginas_con_texto": pag_con_texto, "caracteres": n_car, "articulos_detectados": n_art, "ordinales_detectados": n_ord,
            "c1_texto_nativo": nativo, "c2_no_es_extracto": no_extracto, "c2_marca_extracto": marca_extracto, "c3_parte_dispositiva": dispositiva,
            "c4_expedicion_posterior_al_corte": posterior, "fecha_expedicion": expedicion.isoformat() if expedicion else None, "fecha_expedicion_origen": origen,
            "cumple_los_4_criterios": cumple,
            "cumpliria_con_fecha_del_sitio": nativo and no_extracto and dispositiva and (posterior or (expedicion is None and sitio_posterior))}


def extraer_paginas(ruta: Path) -> list[str]:
    import fitz                                                       # PyMuPDF: herramienta del lote (la app no lo importa)
    with fitz.open(ruta) as doc:
        return [pag.get_text() for pag in doc]


def leer_manifiesto_ok(ruta: Path) -> list[dict]:
    if not Path(ruta).is_file():
        return []
    filas = [json.loads(l) for l in Path(ruta).read_text(encoding="utf-8").splitlines() if l.strip()]
    vistos, out = set(), []
    for f in filas:
        if f.get("estado") == "ok" and f.get("ruta_local") and f["url"] not in vistos:
            vistos.add(f["url"])
            out.append(f)
    return out


def verificar(salida: Path, corte: dt.date, minimo: int = UMBRAL_REGLA, hoy: dt.date | None = None, extraer=None) -> dict:
    """Cuenta sobre los PDF descargados a mano. `extraer(ruta) -> [texto por página]` se puede inyectar (las pruebas lo hacen); por defecto, PyMuPDF."""
    salida = Path(salida)
    extraer = extraer or extraer_paginas
    docs = []
    for f in leer_manifiesto_ok(salida / "manifiesto.jsonl"):
        ruta = salida / "pdf" / f["ruta_local"]
        try:
            paginas = extraer(ruta)
            a = analizar_texto(paginas, f.get("titulo") or "", corte, f.get("fecha_publicacion_sitio"))
        except Exception as e:                                        # noqa: BLE001 — un PDF dañado no detiene el conteo; se informa
            a = {"error": type(e).__name__, "cumple_los_4_criterios": False, "cumpliria_con_fecha_del_sitio": False}
        docs.append({"id": f["sha256"][:12] if f.get("sha256") else Path(f["ruta_local"]).stem[:30], "titulo": f.get("titulo"), "url": f["url"], "fecha_sitio": f.get("fecha_publicacion_sitio"),
                     "lote": f.get("lote"), **a})
    n = len(docs)
    estricto = sum(1 for d in docs if d["cumple_los_4_criterios"])
    laxo = sum(1 for d in docs if d["cumpliria_con_fecha_del_sitio"])
    por_criterio = {c: sum(1 for d in docs if d.get(c)) for c in ("c1_texto_nativo", "c2_no_es_extracto", "c3_parte_dispositiva", "c4_expedicion_posterior_al_corte")}
    return {"fecha_verificacion": (hoy or dt.date.today()).isoformat(), "fecha_corte": corte.isoformat(), "minimo": minimo, "descargadas": n, "cumplen_los_4_criterios": estricto,
            "cumplirian_usando_la_fecha_del_sitio": laxo, "por_criterio": por_criterio, "sin_fecha_de_expedicion_legible": sum(1 for d in docs if d.get("fecha_expedicion") is None and "error" not in d),
            "con_error": sum(1 for d in docs if "error" in d), "regla": "A" if estricto >= minimo else "B",
            "regla_con_fecha_del_sitio": "A" if laxo >= minimo else "B", "documentos": docs}


def resumen_md(r: dict) -> str:
    L = [f"# Verificación de la regla A/B — {r['fecha_verificacion']}", "",
         f"Fecha de corte: **{r['fecha_corte']}** · umbral: **{r['minimo']}** normas · PDF descargados a mano: **{r['descargadas']}**", "",
         f"**Cumplen los 4 criterios: {r['cumplen_los_4_criterios']}** → regla estricta: **Opción {r['regla']}**.",
         f"Usando la fecha de subida al sitio cuando no se pudo leer la de expedición: {r['cumplirian_usando_la_fecha_del_sitio']} → Opción {r['regla_con_fecha_del_sitio']} (indicador, no regla).", "",
         "| Criterio | Cumplen |", "|---|---|"]
    nombres = {"c1_texto_nativo": "1. Texto nativo", "c2_no_es_extracto": "2. No es un extracto", "c3_parte_dispositiva": "3. Con parte dispositiva", "c4_expedicion_posterior_al_corte": "4. Expedición posterior al corte"}
    L += [f"| {nombres[c]} | {n} de {r['descargadas']} |" for c, n in r["por_criterio"].items()]
    L += ["", f"Sin fecha de expedición legible: {r['sin_fecha_de_expedicion_legible']} · con error al abrir el PDF: {r['con_error']}", "",
          "| Id | Título | Fecha sitio | Expedición leída | 1 | 2 | 3 | 4 | Cumple |", "|---|---|---|---|---|---|---|---|---|"]
    for d in r["documentos"]:
        s = lambda k: "sí" if d.get(k) else "no"           # noqa: E731
        L.append(f"| {d['id']} | {(d.get('titulo') or '')[:70].replace('|', '/')} | {d.get('fecha_sitio') or '—'} | {d.get('fecha_expedicion') or '—'} | {s('c1_texto_nativo')} | {s('c2_no_es_extracto')} | "
                 f"{s('c3_parte_dispositiva')} | {s('c4_expedicion_posterior_al_corte')} | **{'sí' if d['cumple_los_4_criterios'] else 'no'}** |")
    L += ["", "Solo conteo y señales estructurales: el informe no contiene texto de los documentos. La decisión A o B es de la investigadora y del tutor; la verificación de la regla no implementa el split `post_corte`.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fecha-corte", default=None, help="AAAA-MM-DD; si se omite, la de config.yaml (cutoffs_llm aprobada)")
    ap.add_argument("--minimo", type=int, default=UMBRAL_REGLA)
    ap.add_argument("--salida", default=None)
    a = ap.parse_args(argv)
    cfg = cargar()
    raiz: Path = cfg["_raiz"]
    salida = Path(a.salida) if a.salida else raiz / "data" / "post_corte"
    try:
        corte = dt.date.fromisoformat(a.fecha_corte) if a.fecha_corte else fecha_corte_aprobada(cfg.get("anti_contaminacion", {}))
        if corte is None:
            raise SinFechaDeCorte("sin fecha de corte (cutoffs_llm vacío y sin --fecha-corte)")
    except SinFechaDeCorte as e:
        print("NO SE EJECUTÓ:", e)
        return 2
    r = verificar(salida, corte, a.minimo)
    carpeta = salida / "verificacion_regla_ab"
    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / f"{r['fecha_verificacion']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    (carpeta / f"{r['fecha_verificacion']}.md").write_text(resumen_md(r), encoding="utf-8")
    print(f"PDF descargados: {r['descargadas']} · cumplen los 4 criterios: {r['cumplen_los_4_criterios']} (umbral {r['minimo']}) → regla estricta: OPCIÓN {r['regla']} "
          f"· con fecha del sitio como respaldo: {r['cumplirian_usando_la_fecha_del_sitio']} → {r['regla_con_fecha_del_sitio']}")
    print("por criterio:", r["por_criterio"], "| sin fecha de expedición legible:", r["sin_fecha_de_expedicion_legible"], "| con error:", r["con_error"])
    print("informe:", carpeta / f"{r['fecha_verificacion']}.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
