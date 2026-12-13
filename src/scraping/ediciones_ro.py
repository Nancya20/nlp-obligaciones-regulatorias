"""Ediciones del Registro Oficial: descarga autorizada y extracción SOLO de las páginas de la norma de ARCOTEL.

Excepción a la regla «nunca bajar ediciones completas», autorizada por la autora el 2026-09-21 con estas condiciones:
  - De cada edición se conservan únicamente las páginas de la norma de ARCOTEL; el resto del contenido se descarta. El PDF completo NO se
    guarda en disco: se lee en memoria, se calcula su hash y se extraen las páginas de la norma.
  - El manifiesto (data/raw/registro_oficial/manifiesto_extractos.jsonl) guarda, por norma: tipo y número de edición, fecha oficial, URL, rango
    de páginas extraído y hash (sha256) del PDF original.
  - Mismas reglas de scraping: robots.txt de cada host (RFC 9309), ≥ 2 s entre peticiones (todos los hosts), User-Agent identificable,
    reanudable y sin forzar accesos (403/429: se registra y se sigue; tras N seguidos se detiene).

Uso:  python -m src.scraping.ediciones_ro --lote reciente|historico|todo [--max N] [--solo-listar]
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fitz
import pandas as pd

from ..config import cargar
from ..corpus.ro_match import _CODIGO_INICIAL, claves, entradas_con_documento, numero_propio
from .indice_ro import naturaleza
from .arcotel import Bloqueado
from .registro_oficial import Registro

ORDINAL_PALABRA = {"primer": 1, "segundo": 2, "tercer": 3, "cuarto": 4, "quinto": 5, "sexto": 6, "septimo": 7, "octavo": 8, "noveno": 9, "decimo": 10}
PRODUCTO_DE = {"registro_oficial": "registro_oficial", "suplemento": "suplemento", "edicion_especial": "edicion_especial"}
MAX_MB = 250


def _may(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", str(t)) if unicodedata.category(c) != "Mn").upper()


def _compacto(t: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", _may(t))


# ------------------------------------------------------------------ objetivos
_ERRATA = re.compile(r"(?:^|:\s*)A la publicaci[oó]n de|FE DE ERRATAS|ERRATA", re.I)


PREFIJOS_EMISOR = {"ARCOTEL": ("ARCOTEL", "ARCP"), "MINTEL": ("MINTEL",)}       # siglas con que empieza el código de las normas de cada emisor autorizado
_CODIGO_ENTIDAD = re.compile(r"^([A-Z]{3,12})[-/]")                               # COGMAR-CDO-038-O-2022, ARCERNNR-012/2022, ARCSA-DE-016-2020-LDCL, MINTELMINTEL-2025-0022


def es_del_emisor(n: dict, emisores: tuple[str, ...] = ("ARCOTEL",)) -> bool:
    """Norma de alguno de los emisores autorizados por el encabezado del Índice o por su número (algunas quedan bajo encabezados mal leídos). Si el número propio lleva la
    sigla de OTRA entidad (COGMAR, ARCERNNR, ARCSA, ARCOTEL bajo el encabezado de MINTEL…), la norma no es del emisor aunque el Índice la muestre bajo su encabezado (columnas
    mezcladas): no se descarga por ella. El código de otra entidad puede ir al inicio del título con el campo vacío."""
    num = numero_propio(n)
    propios = tuple(p for e in emisores for p in PREFIJOS_EMISOR[e])
    for txt in (num, (n.get("titulo") or "").lstrip()):
        m = _CODIGO_ENTIDAD.match(_may(txt))
        if m and not m.group(1).startswith(propios):
            return False
    return n.get("emisor") in emisores or any(k[0].split("-")[0] in emisores for k in claves(num))


def es_arcotel(n: dict) -> bool:
    return es_del_emisor(n, ("ARCOTEL",))


# Actos sobre organizaciones privadas o de personal que el Índice no siempre marca como individuales («Se disuelve la Fundación…», «Se reforma el Estatuto de la Asociación…»).
_INDIVIDUAL_EXTRA = re.compile(r"^(?:SE\s+)?(?:DISUELV|CALIFIC|RECONOC)|ESTATUTOS?\s+(?:DE|DEL)\s+(?:LA\s+|EL\s+|LOS\s+|LAS\s+)?(?:ASOCIACI|FUNDACI|CENTRO|CORPORACI|FEDERACI|C[AÁ]MARA|CLUB|COOPERATIVA)", re.I)


def objetivos(reg: Registro, docs: pd.DataFrame, normas: list[dict], lote: str, emisores: tuple[str, ...] = ("ARCOTEL",)) -> list[dict]:
    """Ediciones con al menos una norma de los emisores dados (general o indeterminada) sin texto en el corpus. Lote 'reciente' = publicadas desde 2025-01-01."""
    # cobertura = normas con texto en el corpus por otra vía; los extractos del propio Registro Oficial no cuentan (su estado lo dice el manifiesto, y si no, no se podría reintentar una edición)
    propios = docs[docs.doc_id.notna() & (docs.origen != "registro_oficial")] if "origen" in docs else docs[docs.doc_id.notna()]
    con = entradas_con_documento(propios, normas)
    grupos: dict[tuple, dict] = {}
    for i, n in enumerate(normas):
        # la naturaleza del Índice mira el primer verbo del título; si el título empieza con el código («01-01SE-ARCOTEL-2024 Desígnese…») queda «indeterminada»: se recalcula sin el código
        nat = n["naturaleza"] if n["naturaleza"] != "indeterminada" else naturaleza(_CODIGO_INICIAL.sub("", n["titulo"], count=1).strip())
        sin_codigo = _CODIGO_INICIAL.sub("", n["titulo"], count=1).strip()
        if (not es_del_emisor(n, emisores) or nat == "individual" or _INDIVIDUAL_EXTRA.search(sin_codigo) or i in con or _ERRATA.search(n["titulo"])
                or not n.get("numero_edicion")):
            continue
        if lote == "reciente" and n["fecha_publicacion"] < "2025-01-01":
            continue
        if lote == "historico" and n["fecha_publicacion"] >= "2025-01-01":
            continue
        clave = (n["tipo_edicion"], int(n["numero_edicion"]), n["fecha_publicacion"], n.get("suplemento_orden") or 0)
        g = grupos.setdefault(clave, {"tipo_edicion": clave[0], "numero_edicion": clave[1], "fecha": clave[2], "orden": clave[3] or None, "normas": []})
        g["normas"].append({"numero_norma": numero_propio(n), "numero_norma_indice": n.get("numero_norma", ""), "titulo": n["titulo"], "emisor_indice": n["emisor"], "indice": n["indice"]})
    return sorted(grupos.values(), key=lambda g: g["fecha"], reverse=True)


TOLERANCIA_DIAS = 3      # el Índice y el listado del sitio difieren en ±1 día en ediciones especiales (p. ej. Índice 2020-05-29 vs listado 2020-05-30)


def _dias(a: str, b: str) -> int:
    return abs((dt.date.fromisoformat(a) - dt.date.fromisoformat(b)).days)


def _tarjetas_mes(reg: Registro, producto: str, anio: int, mes: int, cache: dict) -> list[dict]:
    clave = (producto, anio, mes)
    if clave not in cache:
        m = next((x for x in reg.meses(producto) if (x["anio"], x["mes"]) == (anio, mes)), None)
        cache[clave] = reg.listar_mes(producto, m) if m else None
    return cache[clave] or []


def candidatos_edicion(reg: Registro, obj: dict, cache: dict) -> list[dict]:
    """Tarjetas del listado que corresponden a la edición: producto, número y fecha (± TOLERANCIA_DIAS, la exacta primero; se miran los meses vecinos
    si la tolerancia cruza el mes) y, si se conoce, el orden del suplemento. Si el Índice solo dice «S» (suplemento sin orden) puede haber varios:
    se prueban en orden hasta encontrar la norma. Si el producto del Índice no la tiene, se prueba con los otros productos (misma fecha ±3 días y número)."""
    f = dt.date.fromisoformat(obj["fecha"])
    meses = sorted({(g.year, g.month) for g in (f, f - dt.timedelta(days=TOLERANCIA_DIAS), f + dt.timedelta(days=TOLERANCIA_DIAS))})
    principal = PRODUCTO_DE[obj["tipo_edicion"]]
    for producto in [principal] + [p for p in ("registro_oficial", "suplemento", "edicion_especial") if p != principal]:
        cards = [c for (a, m) in meses for c in _tarjetas_mes(reg, producto, a, m, cache)]
        cand = [c for c in cards if c["numero"] == obj["numero_edicion"] and c["url"] and c["fecha"] and _dias(c["fecha"], obj["fecha"]) <= TOLERANCIA_DIAS]
        if producto == "suplemento" and obj["tipo_edicion"] == "suplemento" and obj["orden"]:
            cand = [c for c in cand if ORDINAL_PALABRA.get(_may(c["producto"]).split()[0].lower(), 0) == obj["orden"]] or cand
        if cand:
            return sorted(cand, key=lambda c: _dias(c["fecha"], obj["fecha"]))
    return []


def url_edicion(reg: Registro, obj: dict, cache: dict) -> tuple[str | None, dict | None]:
    cand = candidatos_edicion(reg, obj, cache)
    return (cand[0]["url"], cand[0]) if cand else (None, None)


# ------------------------------------------------------------------ localizar la norma dentro de la edición
def variantes_numero(numero_norma: str) -> list[re.Pattern]:
    """Expresiones (sobre texto compactado en mayúsculas, sin tildes) con las que puede aparecer el número de la norma en su encabezado."""
    pats = []
    for k in claves(numero_norma):
        if k[0] == "ARCOTEL":
            _, y, s = k
            pats += [re.compile(rf"ARCOTEL(?:[A-Z]{{2,6}})?{y}0*{s}(?!\d)")]
        elif k[0] == "ARCOTEL-DIR":
            _, y, a, b = k
            pats += [re.compile(rf"0*{a}0*{b}(?:S[A-Z]{{1,3}})?ARCOTEL{y}")]        # SO / SE / SRO…: el tipo de sesión cambia de una fuente a otra
        elif k[0].startswith("MINTEL"):
            _, y, s = k                                                            # MINTEL-MINTEL-2026-0003, MINTEL-STAP-2026-0001-R, MINTELCGJ-2025-0005-R
            unidad = k[0][7:]                                                      # "", "STAP" o "CGJ": la numeración se reinicia por unidad
            pats += [re.compile(rf"MINTEL{unidad}{y}0*{s}(?!\d)" if unidad else rf"MINTEL(?:MINTEL)?{y}0*{s}(?!\d)")]
    m = re.fullmatch(r"\s*(\d{1,3})-([A-Z]{2,4})-(AR[A-Z]{2,6})-(\d{4})\s*", _may(numero_norma))          # «04-DE-ARCP-2015»: la sigla del emisor viene mal escrita en el Índice
    if m and not pats:
        pats.append(re.compile(rf"0*{int(m.group(1))}{m.group(2)}AR[A-Z]{{2,6}}{m.group(4)}"))
    return pats


def diagnosticar(paginas: list[str], norma: dict) -> dict:
    """Por qué no se localizó: en qué páginas aparece el número de la norma (en cualquier parte, p. ej. citado en otra) y cuántas páginas no tienen texto."""
    pats = variantes_numero(norma.get("numero_norma", ""))
    return {"paginas_donde_aparece_el_numero": [i + 1 for i, t in enumerate(paginas) if pats and any(p.search(_compacto(t)) for p in pats)][:12],
            "tiene_numero_para_buscar": bool(pats)}


def titulo_util(titulo: str) -> bool:
    """El Índice de algunos meses sale con columnas mezcladas («M R.O. 3 erte p 84 lun…»): un título así no sirve para buscar la norma."""
    palabras = re.findall(r"[A-Za-zÁÉÍÓÚáéíóúÑñ]+", titulo or "")
    sueltas = [w for w in palabras if len(w) == 1 and w.lower() not in "aeouy"]          # letras sueltas: síntoma de columnas mezcladas (las palabras de 2 letras son normales en español)
    return sum(len(w) >= 5 for w in palabras) >= 4 and len(sueltas) / max(1, len(palabras)) < 0.10


def _top(texto: str, n: int = 1600) -> str:
    """Parte alta de la página sin las líneas de cabecera/pie corridos del Registro Oficial."""
    lineas = [ln for ln in texto.splitlines() if "REGISTRO OFICIAL" not in _may(ln)]
    return _compacto("\n".join(lineas)[:n])


_ENCABEZADO_DOC = re.compile(r"^\s*(?:RESOLUCI[OÓ]N|ACUERDO(?:\s+MINISTERIAL)?|DECRETO|ORDENANZA|OFICIO|CIRCULAR|EXTRACTO|CONVENIO|SENTENCIA|DICTAMEN)\b[^\n]{0,60}\b(?:No|NRO|N[º°]|N\.º)", re.I | re.M)


_CORRIDO = re.compile(r"REGISTRO OFICIAL|^\s*\d{1,3}\s*$|^(?:LUNES|MARTES|MIERCOLES|JUEVES|VIERNES|SABADO|DOMINGO)\s+\d{1,2}\s+DE\b")
# Encabezado de un documento nuevo: línea CORTA que termina en su código («RESOLUCIÓN No. ARCOTEL-2026-0102», «Resolución Nro. SENAE-SENAE-2026-0041-RE»).
# Una línea de considerando que cita «Resolución No. X, de fecha …» sigue con prosa y no termina en el código.
_ARRANQUE = re.compile(r"^(?:RESOLUCI[OÓ]N|ACUERDO(?: MINISTERIAL)?|DECRETO(?: EJECUTIVO)?|ORDENANZA|EXTRACTO(?: DE RESOLUCI[OÓ]N)?|CONVENIO|SENTENCIA|DICTAMEN)\b[^\n]{0,40}?\b(?:No\.?|Nro\.?|N[º°]\.?)\s*[A-Za-z0-9][A-Za-z0-9./-]*\s*$", re.I)
_ARRANQUE_PARTIDO = re.compile(r"^(?:RESOLUCI[OÓ]N|ACUERDO(?: MINISTERIAL)?|DECRETO(?: EJECUTIVO)?|ORDENANZA|EXTRACTO|CONVENIO)\b[^\n]{0,40}?\b(?:No\.?|Nro\.?|N[º°]\.?)\s*$", re.I)


def inicia_documento(texto: str) -> str | None:
    """Línea que abre un documento nuevo en esta página: una de las 3 primeras líneas del cuerpo (sin cabeceras ni pies corridos) es «Resolución/Acuerdo/Decreto… No. <código>»
    y termina en el código (o el código va en la línea siguiente). Devuelve esa línea, o None."""
    cuerpo = [ln.strip() for ln in texto.splitlines() if ln.strip() and not _CORRIDO.search(_may(ln))][:4]
    for k, ln in enumerate(cuerpo[:3]):
        if len(ln) <= 90 and _ARRANQUE.match(ln):
            return ln
        if _ARRANQUE_PARTIDO.match(ln) and k + 1 < len(cuerpo):
            return ln + " " + cuerpo[k + 1]
    return None


_DIA_CORRIDO = re.compile(r"^(?:\d{1,3}\s*[-–—]\s*)?(?:LUNES|MARTES|MIERCOLES|JUEVES|VIERNES|SABADO|DOMINGO)\b.*\d{4}(?:\s*[-–—]\s*\d{1,3})?$")
_NRO_ENC = re.compile(r"^(?:RESOLUCI[OÓ]N\s+)?(?:No\.?|Nro\.?|N[º°]\.?)\s*[A-Za-z0-9][A-Za-z0-9./-]*$", re.I)
# «CONSIDERANDO:» / «Considerando:» / «VISTOS:» solos en su línea (o con dos puntos y texto detrás). Una línea de prosa que empieza con el gerundio («Considerando que…») NO es la
# marca de un encabezado: sin esta distinción una frase del cuerpo de la norma la partía en dos (caso real: ARCOTEL-2025-0126).
_CONSIDERANDO = re.compile(r"^(?:CONSIDERANDO|VISTOS|EXPOSICI[OÓ]N DE MOTIVOS)\s*(?::|$)", re.I)


def _utiles(texto: str) -> list[str]:
    """Líneas del cuerpo de una página, sin cabeceras corridas del Registro Oficial ni números de página."""
    return [ln.strip() for ln in texto.splitlines() if ln.strip() and not _CORRIDO.search(_may(ln)) and not _DIA_CORRIDO.match(_may(ln.strip()))]


def es_sumario(texto: str) -> bool:
    """Página de índice de la edición (columna «Págs.» o «SUMARIO»): lista los documentos con su página de inicio y no es contenido de ninguno."""
    arriba = _may(texto[:700])
    return "SUMARIO" in arriba or bool(re.search(r"\bPAGS?\.", arriba))


def _seguido_de_considerando(plano: list[tuple[int, str]], k: int, ventana: int = 9) -> bool:
    return any(_CONSIDERANDO.match(s) for _, s in plano[k + 1:k + 1 + ventana])


def refinar_rango(paginas: list[str], norma: dict) -> tuple[int, int] | None:
    """(inicio, fin) 1-based, DENTRO de `paginas`, de la norma, con criterio de línea (no solo de tope de página): el encabezado de cada documento del Registro Oficial es
    una línea corta con su código («Nro. ARCOTEL-2020-00074», «RESOLUCIÓN No. …») seguida en pocas líneas por «Considerando». La norma empieza en la línea de ese tipo que lleva su
    número y termina donde empieza el siguiente encabezado de otro documento (la página de corte se comparte si el encabezado va a mitad de página). Sirve para ediciones
    donde una norma abre a mitad de página y la búsqueda por tope de página la pierde o toma la página del sumario. None si no encuentra su encabezado."""
    pats = variantes_numero(norma.get("numero_norma", ""))
    if not pats:
        return None
    plano = [(i, ln) for i, t in enumerate(paginas) if not es_sumario(t) for ln in _utiles(t)]
    ini = next((k for k, (_, ln) in enumerate(plano) if len(ln) <= 110 and any(p.search(_compacto(ln)) for p in pats) and _seguido_de_considerando(plano, k, 10)), None)
    if ini is None:
        return None
    pag_ini, fin_pag = plano[ini][0], len(paginas) - 1
    for k in range(ini + 1, len(plano)):
        i, ln = plano[k]
        if len(ln) <= 90 and (_NRO_ENC.match(ln) or _ARRANQUE.match(ln)) and not any(p.search(_compacto(ln)) for p in pats) and _seguido_de_considerando(plano, k):
            primeras = [x for x, (pi, _) in enumerate(plano) if pi == i][:2]         # solo si va al tope de la página: con más líneas antes, esas líneas son el final de nuestra norma
            fin_pag = i - 1 if k in primeras else i
            break
    return pag_ini + 1, max(fin_pag, pag_ini) + 1


def localizar(paginas: list[str], norma: dict) -> dict:
    """Rango de páginas (1-based, inclusivo) de la norma dentro de la edición. Método: número de la norma en la parte alta de la página
    (tras el sumario) y, si no hay número, las palabras del título. Fin: la página anterior al encabezado de otro documento. Después se afina por líneas
    (`refinar_rango`): corrige inicios que caen en el sumario o a mitad de página y finales que se pasan a documentos de otras entidades."""
    n = len(paginas)
    pats = variantes_numero(norma.get("numero_norma", ""))
    ref = refinar_rango(paginas, norma)                            # 1.º y más fiable: encabezado con su número («Nro. …» / «RESOLUCIÓN No. …») + «Considerando», en cualquier parte de la página
    if ref is not None:
        inicio, fin = ref[0] - 1, ref[1] - 1
        while fin > inicio and es_colofon(paginas[fin]):
            fin -= 1
        return {"estado": "ok", "metodo": "encabezado_por_lineas", "inicio": inicio + 1, "fin": fin + 1}
    inicio, metodo = None, None                                    # si no hay tal encabezado, los métodos más débiles (el resultado casi siempre queda en «revisar»)
    for i, t in enumerate(paginas):
        if i < 3 and es_sumario(t):
            continue
        top = _top(t)
        if pats and any(p.search(top) for p in pats):
            inicio, metodo = i, "numero_en_encabezado"
            break
    if inicio is None and pats:                                   # el número puede aparecer más abajo en la primera página de la norma
        for i, t in enumerate(paginas):
            if i < 3 and es_sumario(t):
                continue
            if any(p.search(_compacto(t)) for p in pats) and _ENCABEZADO_DOC.search("\n".join(ln for ln in t.splitlines() if "REGISTRO OFICIAL" not in _may(ln))[:1200]):
                inicio, metodo = i, "numero_en_pagina_con_encabezado"
                break
    if inicio is None:                                            # sin número usable: palabras significativas del título
        palabras = [w for w in re.findall(r"[A-ZÁÉÍÓÚÑ]{5,}", _may(norma.get("titulo", ""))) if w not in ("RESOLUCION", "EXPIDE", "REFORMA", "APRUEBA")][:8]
        mejor = (0.0, None)
        for i, t in enumerate(paginas):
            if i < 3 and es_sumario(t):
                continue
            top = _may("\n".join(ln for ln in t.splitlines() if "REGISTRO OFICIAL" not in _may(ln))[:1600])
            score = sum(w in top for w in palabras) / max(1, len(palabras))
            if score > mejor[0]:
                mejor = (score, i)
        if mejor[1] is not None and mejor[0] >= 0.75 and len(palabras) >= 4:
            inicio, metodo = mejor[1], f"titulo({mejor[0]:.2f})"
    if inicio is None:
        return {"estado": "no_localizada", "metodo": None}
    fin = n - 1
    for j in range(inicio + 1, n):
        linea = inicia_documento(paginas[j])
        if linea and not any(p.search(_compacto(linea)) for p in pats):
            fin = j - 1                                     # la página j abre OTRO documento (institución + «RESOLUCIÓN No. …» en mayúsculas)
            break
    while fin > inicio and es_colofon(paginas[fin]):    # la última página de la edición es el colofón del Registro Oficial, no parte de la norma
        fin -= 1
    return {"estado": "ok", "metodo": metodo, "inicio": inicio + 1, "fin": fin + 1}


_COLOFON = re.compile(r"Al servicio del pa[ií]s desde el 1|www\.registroficial\.gob\.ec|Calle Ma[ñn]osca|Atenci[oó]n ciudadana|gratuidad de la publicaci[oó]n virtual|"
                      r"Resoluci[oó]n Administrativa No\.? 010-AD-CC-2019", re.I)


def es_colofon(texto: str) -> bool:
    """Página final del Registro Oficial (gratuidad de la publicación, dirección, teléfono, web): no es contenido de ninguna norma.
    Se exige que tenga varias marcas y poco texto; una página de norma con el pie del Registro Oficial no se toca."""
    marcas = {m.group(0).lower()[:14] for m in _COLOFON.finditer(texto)}
    return len(marcas) >= 3 and len(texto.strip()) < 1600


def verificar(paginas: list[str], ini: int, fin: int, norma: dict) -> dict:
    """Comprobaciones baratas del extracto: número en la primera página, cierre de la norma y tamaño."""
    tramo = paginas[ini - 1:fin]
    comp = _compacto(" ".join(tramo))
    pats = variantes_numero(norma.get("numero_norma", ""))
    return {"numero_en_primera_pagina": bool(pats and any(p.search(_compacto(tramo[0])) for p in pats)) if tramo else False,
            "tiene_cierre": bool(re.search(r"DADOEN|COMUNIQUESE|PUBLIQUESE|DISPOSICIONFINAL|DISPOSICIONESFINALES|FIRMADO|F\.", comp)),
            "n_paginas": fin - ini + 1, "caracteres": sum(len(t) for t in tramo)}


def extraer_paginas(pdf_bytes: bytes, ini: int, fin: int, destino: Path) -> None:
    with fitz.open(stream=pdf_bytes, filetype="pdf") as src, fitz.open() as out:
        out.insert_pdf(src, from_page=ini - 1, to_page=fin - 1)
        destino.parent.mkdir(parents=True, exist_ok=True)
        out.save(str(destino), garbage=4, deflate=True)


def nombre_extracto(norma: dict, obj: dict) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", norma.get("numero_norma") or "").strip("_") or "sin_numero_" + hashlib.sha1((norma.get("titulo") or "").encode("utf-8")).hexdigest()[:8]
    orden = f"S{obj['orden']}" if obj["orden"] else ("EE" if obj["tipo_edicion"] == "edicion_especial" else "")
    return f"{base}_RO{obj['numero_edicion']}{orden}_{obj['fecha']}.pdf"


# ------------------------------------------------------------------ descarga y proceso
def leer_manifiesto(ruta: Path) -> list[dict]:
    if not ruta.exists():
        return []
    return [json.loads(ln) for ln in ruta.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _recortar_rango(arch: Path, ini: int, fin: int) -> str:
    """Deja en el extracto solo las páginas ini..fin (1-based, dentro del archivo); devuelve el sha256 del archivo resultante. Antes de recortar guarda una copia del extracto
    completo en `normas_sin_afinar/` (una sola vez): un recorte mal decidido no puede perder páginas de la norma sin remedio."""
    respaldo = arch.parent.parent / "normas_sin_afinar" / arch.name
    if not respaldo.exists():
        respaldo.parent.mkdir(parents=True, exist_ok=True)
        respaldo.write_bytes(arch.read_bytes())
    tmp = arch.with_suffix(".tmp.pdf")
    with fitz.open(str(arch)) as d, fitz.open() as out:
        out.insert_pdf(d, from_page=ini - 1, to_page=fin - 1)
        out.save(str(tmp), garbage=4, deflate=True)
    tmp.replace(arch)
    return hashlib.sha256(arch.read_bytes()).hexdigest()


def _recortar_extracto(arch: Path, n_paginas: int) -> str:
    return _recortar_rango(arch, 1, n_paginas)


def compactar_manifiesto(salida: Path) -> dict:
    """Postproceso idempotente del manifiesto y de los extractos guardados:
      1. quita filas duplicadas (misma norma, URL, estado y rango), p. ej. las que dejó una corrida simultánea;
      2. recorta la página de colofón del Registro Oficial si quedó al final de un extracto con capa de texto (se anota en la fila);
      3. registra el hash del extracto (sha256_extracto) además del hash del PDF original.
    Reescribe el manifiesto de forma atómica. Devuelve conteos."""
    ruta = salida / "manifiesto_extractos.jsonl"
    filas, vistas, cont = leer_manifiesto(ruta), set(), {"leidas": 0, "duplicadas": 0, "colofon_recortado": 0, "afinados": 0, "sin_encabezado_confirmado": 0}
    cont["leidas"] = len(filas)
    # un intento posterior que sí la encontró reemplaza a los resultados negativos de esa misma norma (los candidato_sin_la_norma se conservan: son la traza de cada PDF bajado)
    con_extracto = {(f.get("numero_norma"), f.get("numero_edicion")) for f in filas if f.get("estado") in ("ok", "revisar")}
    reemplazables = ("no_localizada", "edicion_no_encontrada_en_el_listado", "descarga_fallida", "omitida_sin_identificador")
    filas = [f for f in filas if not (f.get("estado") in reemplazables and (f.get("numero_norma"), f.get("numero_edicion")) in con_extracto)]
    cont["reemplazadas"] = cont["leidas"] - len(filas)
    nuevas = []
    for f in filas:
        clave = (f.get("numero_norma"), f.get("url"), f.get("estado"), tuple(f.get("paginas_extraidas") or ()))
        if clave in vistas:
            cont["duplicadas"] += 1
            continue
        vistas.add(clave)
        arch = salida / f["archivo"] if f.get("archivo") else None
        if arch is not None and arch.exists() and f.get("estado") in ("ok", "revisar"):
            tmp = None
            with fitz.open(str(arch)) as d:
                textos = [p.get_text() for p in d]
                k = len(textos)
                while k > 1 and es_colofon(textos[k - 1]):
                    k -= 1
                if k < len(textos):
                    tmp = arch.with_suffix(".tmp.pdf")
                    with fitz.open() as out:
                        out.insert_pdf(d, from_page=0, to_page=k - 1)
                        out.save(str(tmp), garbage=4, deflate=True)
            if tmp is not None:                              # el original ya está cerrado (en Windows no se puede reemplazar abierto)
                quitadas = len(textos) - k
                tmp.replace(arch)
                f["paginas_extraidas"] = [f["paginas_extraidas"][0], f["paginas_extraidas"][1] - quitadas]
                f["paginas_colofon_descartadas"] = f.get("paginas_colofon_descartadas", 0) + quitadas
                f["verificacion"] = {**(f.get("verificacion") or {}), "n_paginas": k}
                cont["colofon_recortado"] += 1
            # afinado por líneas de los extractos con capa de texto: quita el sumario del inicio y los documentos de otras entidades del final (ediciones antiguas)
            with fitz.open(str(arch)) as d:
                textos = [p.get_text() for p in d]
            if textos and sum(len(t.strip()) >= 80 for t in textos) / len(textos) >= 0.6:
                ref = refinar_rango(textos, {"numero_norma": f.get("numero_norma", "")})
                if ref is not None and ref != (1, len(textos)):
                    base = f["paginas_extraidas"][0]
                    antes, n_antes = list(f["paginas_extraidas"]), len(textos)
                    f["sha256_extracto"] = _recortar_rango(arch, ref[0], ref[1])
                    f["paginas_extraidas"] = [base + ref[0] - 1, base + ref[1] - 1]
                    f["afinado"] = {"antes": antes, "despues": f["paginas_extraidas"]}
                    f["verificacion"] = {**(f.get("verificacion") or {}), "n_paginas": ref[1] - ref[0] + 1}
                    if n_antes - (ref[1] - ref[0] + 1) > 5:                   # un recorte grande cambia mucho el extracto: la autora lo ve en la lista de revisión
                        f["estado"] = "revisar"
                    cont["afinados"] += 1
                elif ref is None and len(textos) > 15 and f.get("estado") == "ok":
                    f["estado"] = "revisar"                                  # con tanto texto y sin poder confirmar el encabezado de la norma, no se da por buena
                    f["nota_rango"] = "no se pudo confirmar el encabezado de la norma dentro del extracto"
                    cont["sin_encabezado_confirmado"] += 1
            f["sha256_extracto"] = hashlib.sha256(arch.read_bytes()).hexdigest()
        nuevas.append(f)
    # dos extractos de la misma edición con páginas en común: alguno de los dos rangos está mal (o una norma incluye a la otra) → a revisión con la nota
    por_url: dict[str, list[dict]] = {}
    for f in nuevas:
        if f.get("paginas_extraidas") and f.get("url"):
            por_url.setdefault(f["url"], []).append(f)
    cont["solapados"], cont["recortados_por_solape"] = 0, 0
    for fs in por_url.values():
        for i, a in enumerate(fs):
            for b in fs[i + 1:]:
                if a["archivo"] == b["archivo"]:
                    continue
                # dos normas cortas pueden compartir UNA página (la que cierra a una y abre a la otra); compartir dos o más es un solapamiento
                if min(a["paginas_extraidas"][1], b["paginas_extraidas"][1]) - max(a["paginas_extraidas"][0], b["paginas_extraidas"][0]) < 1:
                    continue
                primero, segundo = (a, b) if a["paginas_extraidas"][0] < b["paginas_extraidas"][0] else (b, a)
                p0, p1 = primero["paginas_extraidas"]
                q0 = segundo["paginas_extraidas"][0]
                if q0 > p0 and (salida / primero["archivo"]).exists() and not primero.get("recortada_por_solape"):
                    # la segunda norma abre dentro del rango de la primera (a mitad de página, por eso el corte por encabezado no la vio): la primera termina en esa página
                    recorte_a = _recortar_extracto(salida / primero["archivo"], q0 - p0 + 1)
                    primero["paginas_extraidas"] = [p0, q0]
                    primero["recortada_por_solape"] = f"terminaba en la pág. {p1}; se recortó a la pág. {q0}, donde abre {segundo['numero_norma']}"
                    primero["verificacion"] = {**(primero.get("verificacion") or {}), "n_paginas": q0 - p0 + 1}
                    primero["sha256_extracto"] = recorte_a
                    cont["recortados_por_solape"] += 1
                if primero.get("recortada_por_solape"):            # ya comparten solo la página de corte: la segunda queda como estaba; la primera se revisa
                    primero["estado"] = "revisar"
                    primero["nota_solape"] = primero["recortada_por_solape"]
                else:                                               # misma página de inicio o archivo ausente: no se puede decidir cuál rango está mal
                    for x, y in ((primero, segundo), (segundo, primero)):
                        x["estado"] = "revisar"
                        x["nota_solape"] = f"comparte páginas con {y['numero_norma']} ({y['paginas_extraidas'][0]}–{y['paginas_extraidas'][1]})"
                cont["solapados"] += 1
    tmp_m = ruta.with_suffix(".jsonl.tmp")
    tmp_m.write_text("".join(json.dumps(f, ensure_ascii=False) + chr(10) for f in nuevas), encoding="utf-8")
    tmp_m.replace(ruta)
    cont["finales"] = len(nuevas)
    return cont


def ocr_paginas(datos: bytes, cfg: dict, hilos: int = 6, dpi: int = 150, solo: list[int] | None = None) -> list[str]:
    """OCR de las páginas de una edición (todas, o solo los índices 0-based de `solo`), solo para localizar la norma. Devuelve una lista del largo de la edición
    (texto vacío en las que no se leyeron). Las imágenes viven en un directorio temporal que se borra al salir."""
    from ..corpus.ocr import ocr_pagina, rutas_ocr
    os.environ["OMP_THREAD_LIMIT"] = "1"
    exe, tessdata = rutas_ocr(cfg)
    with fitz.open(stream=datos, filetype="pdf") as d, tempfile.TemporaryDirectory() as tmp:
        elegidas = list(range(len(d))) if solo is None else sorted(set(solo))
        pngs = []
        for i in elegidas:
            png = Path(tmp) / f"p{i}.png"
            d[i].get_pixmap(dpi=dpi, colorspace=fitz.csGRAY).save(str(png))
            pngs.append(png)
        with ThreadPoolExecutor(hilos) as ex:
            leidas = list(ex.map(lambda x: ocr_pagina(x, exe, tessdata, cfg["ocr"])["texto"], pngs))
        salida = [""] * len(d)
        for i, t in zip(elegidas, leidas):
            salida[i] = t
        return salida


def descargar_en_memoria(reg: Registro, url: str) -> bytes | None:
    r = reg.cli.get(url, stream=True)
    if r is None or r.status_code != 200:
        reg.cli.registrar("descarga_fallida", url=url, codigo=getattr(r, "status_code", None))
        return None
    cuerpo = bytearray()
    for trozo in r.iter_content(65536):
        cuerpo += trozo
        if len(cuerpo) > MAX_MB * 1024 * 1024:
            reg.cli.registrar("descarga_excede_limite", url=url, mb=MAX_MB)
            return None
    if not bytes(cuerpo[:5]).startswith(b"%PDF"):
        reg.cli.registrar("no_es_pdf", url=url, inicio=bytes(cuerpo[:20]).decode("latin-1"))
        return None
    return bytes(cuerpo)


def procesar_edicion(reg: Registro, obj: dict, cache_listados: dict, salida: Path, manifiesto: Path) -> list[dict]:
    """Descarga la edición en memoria (una o varias si el Índice no dice qué suplemento), extrae las páginas de cada norma de ARCOTEL y descarta el
    resto. Devuelve las filas del manifiesto."""
    cands = candidatos_edicion(reg, obj, cache_listados)
    base = {"tipo_edicion": obj["tipo_edicion"], "suplemento_orden": obj["orden"], "numero_edicion": obj["numero_edicion"], "fecha_publicacion": obj["fecha"]}
    pendientes = list(obj["normas"])
    filas: list[dict] = []
    if not cands:
        filas = [{**base, "url": None, "numero_norma": n["numero_norma"], "titulo": n["titulo"][:200], "estado": "edicion_no_encontrada_en_el_listado"} for n in pendientes]
        pendientes = []
    for card in cands:
        if not pendientes:
            break
        url = card["url"]
        b = {**base, "url": url, "producto_listado": card["producto"], "paginas_listado": card["paginas"], "fecha_listado": card["fecha"]}      # fecha_listado: la del sitio; puede diferir 1 día de la del Índice
        datos = descargar_en_memoria(reg, url)
        if datos is None:
            filas += [{**b, "numero_norma": n["numero_norma"], "titulo": n["titulo"][:200], "estado": "descarga_fallida"} for n in pendientes]
            pendientes = []
            break
        sha, ahora = hashlib.sha256(datos).hexdigest(), dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        with fitz.open(stream=datos, filetype="pdf") as d:
            paginas = [p.get_text() for p in d]
        sin_texto = sum(1 for t in paginas if len(t.strip()) < 80)
        metodo_texto = "capa_de_texto"
        if sin_texto > len(paginas) * 0.5:                 # edición escaneada: se lee por OCR solo para localizar la norma
            paginas, metodo_texto = ocr_paginas(datos, reg.cfg), "ocr"
        siguen = []
        ocr_parcial_hecho = False
        for n in pendientes:
            loc = localizar(paginas, n)
            if loc["estado"] != "ok" and metodo_texto == "capa_de_texto" and 0 < sin_texto and not ocr_parcial_hecho:
                # edición mixta: algunas páginas son imagen sin texto (la norma puede estar entre ellas). Se lee por OCR solo lo que no tiene texto y se reintenta.
                vacias = [i for i, t in enumerate(paginas) if len(t.strip()) < 80]
                leidas = ocr_paginas(datos, reg.cfg, solo=vacias[:250])
                paginas = [leidas[i] if i in set(vacias[:250]) else t for i, t in enumerate(paginas)]
                metodo_texto, ocr_parcial_hecho = "mixto", True
                loc = localizar(paginas, n)
            fila = {**b, "sha256_original": sha, "bytes_original": len(datos), "paginas_edicion": len(paginas), "paginas_sin_texto": sin_texto, "fecha_descarga": ahora,
                    "metodo_texto": metodo_texto, "numero_norma": n["numero_norma"], "titulo": n["titulo"][:200], "emisor_indice": n["emisor_indice"]}
            if loc["estado"] != "ok":
                siguen.append(n)                       # quizá esté en otro suplemento del mismo número
                filas.append({**fila, "estado": "candidato_sin_la_norma", "diagnostico": diagnosticar(paginas, n)})
                continue
            ver = verificar(paginas, loc["inicio"], loc["fin"], n)
            nombre = nombre_extracto(n, obj)
            extraer_paginas(datos, loc["inicio"], loc["fin"], salida / "normas" / nombre)
            ok = ver["numero_en_primera_pagina"] and ver["tiene_cierre"] and ver["n_paginas"] <= 60 and metodo_texto == "capa_de_texto"   # ubicada con ayuda de OCR → siempre a revisar
            filas.append({**fila, "estado": "ok" if ok else "revisar", "metodo": loc["metodo"], "paginas_extraidas": [loc["inicio"], loc["fin"]],
                          "verificacion": ver, "archivo": f"normas/{nombre}"})
        del datos                                        # el PDF completo no se conserva
        pendientes = siguen
    for n in pendientes:                                 # ningún candidato la contenía
        filas.append({**base, "url": None, "numero_norma": n["numero_norma"], "titulo": n["titulo"][:200], "estado": "no_localizada"})
    with open(manifiesto, "a", encoding="utf-8") as fh:
        for f in filas:
            fh.write(json.dumps(f, ensure_ascii=False) + chr(10))
    return filas


def _tabla_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    filas = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    filas += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return chr(10).join(filas)


def _razon_revision(r: dict) -> str:
    v = r.get("verificacion") or {}
    rs = []
    if r.get("metodo_texto") in ("ocr", "mixto"):
        rs.append("ubicada con ayuda de OCR")
    if v and not v.get("numero_en_primera_pagina"):
        rs.append("sin el número en la primera página")
    if v and not v.get("tiene_cierre"):
        rs.append("sin cierre reconocible")
    if v and v.get("n_paginas", 0) > 60:
        rs.append(f"{v['n_paginas']} páginas")
    if isinstance(r.get("nota_solape"), str):
        rs.append(r["nota_solape"])
    if isinstance(r.get("afinado"), dict):
        a = r["afinado"]
        rs.append(f"afinado por líneas ({a['antes'][0]}–{a['antes'][1]} → {a['despues'][0]}–{a['despues'][1]}): había arrastrado el sumario o documentos de otras entidades")
    if isinstance(r.get("nota_rango"), str):
        rs.append(r["nota_rango"])
    return "; ".join(rs) or "—"


def resumen_manifiesto(raiz: Path, salida: Path) -> str:
    """Informe de auditoría de las descargas de ediciones: qué se bajó, qué se extrajo, qué falló y por qué, y el comportamiento del servidor (errores y bloqueos)."""
    df = pd.DataFrame(leer_manifiesto(salida / "manifiesto_extractos.jsonl"))
    L = ["# Ediciones del Registro Oficial: extractos de normas de ARCOTEL", "",
         "Descarga autorizada por la autora el 2026-09-21. De cada edición solo se conservan las páginas de la norma de ARCOTEL; el PDF completo no se guarda (solo su hash). "
         "Este informe se regenera con `python -m src.scraping.ediciones_ro --resumen`.", ""]
    if df.empty:
        return chr(10).join(L + ["(manifiesto vacío)"])
    con_hash = df[df.sha256_original.notna()]
    bajadas = con_hash.drop_duplicates("sha256_original")
    ext = df[df.estado.isin(["ok", "revisar"])]
    paginas = sum(f["paginas_extraidas"][1] - f["paginas_extraidas"][0] + 1 for f in ext.to_dict("records"))
    en_disco = sum((salida / a).stat().st_size for a in ext.archivo.dropna() if (salida / a).exists()) / 1e6
    L += ["## 1. Resumen", "",
          f"- Ediciones (PDF) descargadas: **{len(bajadas)}** ({bajadas.bytes_original.sum() / 1e6:,.0f} MB descargados en total, ninguno conservado; cada uno con su sha256 en el manifiesto).",
          f"- Ediciones distintas por número y fecha: {con_hash.drop_duplicates(['numero_edicion', 'fecha_publicacion']).shape[0]} "
          "(una edición puede exigir bajar varios suplementos del mismo número hasta dar con el que trae la norma).",
          f"- Normas extraídas: **{len(ext)}** ({int((df.estado == 'ok').sum())} `ok`, {int((df.estado == 'revisar').sum())} `revisar`) · páginas conservadas: {paginas} · tamaño de los extractos en disco: {en_disco:,.0f} MB.",
          f"- Postproceso local (sin nuevas descargas): {int(ext.get('afinado', pd.Series(dtype=object)).notna().sum())} extractos afinados por líneas (quitan el sumario y documentos de otras entidades que la primera ubicación había arrastrado), "
          f"{int(ext.get('paginas_colofon_descartadas', pd.Series(dtype=float)).fillna(0).gt(0).sum())} con la página de colofón del Registro Oficial descartada, "
          f"{int(ext.get('recortada_por_solape', pd.Series(dtype=object)).notna().sum())} recortados por solaparse con la norma siguiente.", ""]
    orden = {"ok": 0, "revisar": 1, "no_localizada": 2, "edicion_no_encontrada_en_el_listado": 3, "descarga_fallida": 4, "omitida_sin_identificador": 5, "candidato_sin_la_norma": 9}
    fin = df.assign(_o=df.estado.map(orden).fillna(8)).sort_values("_o").drop_duplicates(["numero_norma", "numero_edicion", "fecha_publicacion", "titulo"])
    fin = fin[fin.estado != "candidato_sin_la_norma"]
    L += ["## 2. Resultado por norma", "", _tabla_md(fin.estado.value_counts().rename_axis("estado").reset_index(name="normas")), ""]
    por_anio = fin.assign(anio=fin.fecha_publicacion.str[:4]).pivot_table(index="anio", columns="estado", values="titulo", aggfunc="count", fill_value=0).reset_index()
    L += ["Por año de publicación:", "", _tabla_md(por_anio), ""]
    rev = fin[fin.estado == "revisar"]
    if len(rev):
        rv = pd.DataFrame([{"edición": f"{r['numero_edicion']} ({r['fecha_publicacion']})", "norma": str(r["numero_norma"])[:28], "páginas": f"{r['paginas_extraidas'][0]}–{r['paginas_extraidas'][1]} de {int(r['paginas_edicion'])}",
                            "motivo de revisión": _razon_revision(r)} for r in rev.sort_values("fecha_publicacion", ascending=False).to_dict("records")])
        L += ["## 3. Extractos a revisar", "",
              "«Revisar» no significa error: significa que la ubicación no pudo confirmarse solo con la capa de texto. Un extracto ubicado con OCR se lee de nuevo por OCR en el pipeline "
              "y sus fragmentos van a revisión visual antes de entrar a un gold.", "", _tabla_md(rv), ""]
    malas = fin[~fin.estado.isin(["ok", "revisar"])]
    if len(malas):
        mm = pd.DataFrame([{"edición": f"{r['numero_edicion']} ({r['fecha_publicacion']})", "norma": str(r["numero_norma"])[:28] or "(sin número)", "estado": r["estado"], "título": str(r["titulo"])[:70]}
                           for r in malas.sort_values("fecha_publicacion", ascending=False).to_dict("records")])
        L += ["## 4. Normas sin extracto", "", _tabla_md(mm), ""]
    dif = con_hash[con_hash.fecha_listado.notna() & (con_hash.fecha_listado != con_hash.fecha_publicacion)].drop_duplicates(["numero_edicion", "fecha_publicacion"])
    if len(dif):
        L += ["## 5. Fecha del Índice distinta de la del listado del sitio", "",
              f"{len(dif)} edición(es) tienen fecha del Índice distinta de la del listado (±1–3 días). La fecha canónica de los splits sigue siendo la del Índice; `fecha_listado` queda en el manifiesto.", ""]
    ev = [json.loads(ln) for ln in (raiz / "reports" / "scraping_registro_oficial.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    conteo = Counter(e.get("evento") for e in ev)
    codigos = Counter(str(e.get("codigo")) for e in ev if e.get("evento") in ("bloqueado", "detenido", "descarga_fallida", "error_servidor"))
    L += ["## 6. Comportamiento del servidor", "",
          f"- Peticiones de las corridas de ediciones (suma de `fin_ediciones`): {sum(e.get('peticiones', 0) for e in ev if e.get('evento') == 'fin_ediciones')}.",
          f"- Eventos: {dict(conteo)}; códigos de error registrados: {dict(codigos) or 'ninguno'}.",
          f"- Bloqueos (403/429) o detenciones: **{conteo.get('bloqueado', 0) + conteo.get('detenido', 0)}**. Los `error_red` y `error_servidor` son fallos transitorios reintentados con espera.", ""]
    return chr(10).join(L)


@contextlib.contextmanager
def instancia_unica(ruta: Path):
    """Impide dos corridas simultáneas: duplicarían las peticiones al servidor (rompe la regla de ≥ 2 s entre peticiones) y las filas del manifiesto.
    El bloqueo es del sistema operativo: si el proceso muere, se libera solo."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fh = open(ruta, "a+")
    try:
        fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        raise SystemExit(f"Ya hay otra corrida de ediciones_ro en marcha (bloqueo en {ruta}); no se lanza una segunda.")
    try:
        yield
    finally:
        fh.close()


def main():
    if "--resumen" in sys.argv and not {"--compactar", "--lote"} & set(sys.argv):      # el resumen solo lee: se puede pedir con una descarga en marcha
        _correr()
        return
    with instancia_unica(cargar()["_raiz"] / "data" / "raw" / "registro_oficial" / ".descarga.lock"):
        _correr()


def _correr():
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument("--lote", choices=["reciente", "historico", "todo"], default="reciente")
    ap.add_argument("--emisores", default="ARCOTEL", help="emisores cuyas normas se extraen, separados por coma (ARCOTEL, MINTEL). MINTEL autorizado por la autora el 2026-09-21 (2025–2026)")
    ap.add_argument("--max", type=int, default=None, help="máximo de ediciones a descargar en esta corrida")
    ap.add_argument("--solo-listar", action="store_true", help="solo muestra qué ediciones se bajarían (resuelve las URL por el listado; no descarga)")
    ap.add_argument("--anios", default=None, help="lista de años separados por coma (p. ej. 2015,2018): solo ediciones publicadas esos años")
    ap.add_argument("--reintentar", action="store_true", help="vuelve a intentar también las ediciones con resultado no_localizada / descarga_fallida (cada una cuesta una descarga)")
    ap.add_argument("--resumen", action="store_true", help="escribe reports/ediciones_ro_extractos.md (auditoría de lo descargado y extraído) y termina")
    ap.add_argument("--compactar", action="store_true", help="solo postprocesa el manifiesto y los extractos (duplicados, colofón, hash del extracto); no descarga")
    args = ap.parse_args()
    if args.compactar or args.resumen:
        cfg0 = cargar()
        salida0 = cfg0["_raiz"] / cfg0["scraping"]["registro_oficial"]["salida"]
        if args.compactar:
            print(compactar_manifiesto(salida0))
        if args.resumen:
            (cfg0["_raiz"] / "reports" / "ediciones_ro_extractos.md").write_text(resumen_manifiesto(cfg0["_raiz"], salida0), encoding="utf-8")
            print("escrito reports/ediciones_ro_extractos.md")
        return
    cfg = cargar()
    reg = Registro(cfg)
    docs = pd.read_parquet(cfg["_raiz"] / "data" / "interim" / "inventario_docs.parquet")
    normas = [json.loads(ln) for ln in (reg.salida / "manifiesto_normas.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    manifiesto = reg.salida / "manifiesto_extractos.jsonl"
    # «hechas» = ediciones ya intentadas con un resultado firme. edicion_no_encontrada_en_el_listado no cuesta descarga y la resolución de URL mejoró
    # (tolerancia de ±3 días), así que se reintenta siempre; no_localizada y descarga_fallida cuestan una descarga: solo con --reintentar.
    estados_firmes = ["ok", "revisar", "edicion_escaneada_sin_capa_de_texto"]          # omitida_sin_identificador tampoco cuesta descarga: se reevalúa siempre
    if not args.reintentar:
        estados_firmes += ["no_localizada", "descarga_fallida"]
    # Por NORMA, no por edición: una edición ya bajada para una norma de ARCOTEL puede traer además una de MINTEL que aún no se ha extraído.
    hechas = {(f["tipo_edicion"], f["numero_edicion"], f["fecha_publicacion"], f.get("suplemento_orden") or 0, f.get("numero_norma") or str(f.get("titulo", ""))[:60])
              for f in leer_manifiesto(manifiesto) if f.get("estado") in estados_firmes}
    emisores = tuple(e.strip().upper() for e in args.emisores.split(",") if e.strip())
    objs = []
    for o in objetivos(reg, docs, normas, args.lote, emisores):
        clave = (o["tipo_edicion"], o["numero_edicion"], o["fecha"], o["orden"] or 0)
        o["normas"] = [n for n in o["normas"] if clave + (n["numero_norma"] or n["titulo"][:60],) not in hechas]
        if o["normas"]:
            objs.append(o)
    # normas sin número usable y con el título del Índice ilegible: no hay con qué buscarlas en la edición → no se descarga por ellas (queda registrado)
    omitidas = []
    for o in objs:
        util = [n for n in o["normas"] if variantes_numero(n["numero_norma"]) or titulo_util(n["titulo"])]
        for n in o["normas"]:
            if n not in util:
                omitidas.append({"tipo_edicion": o["tipo_edicion"], "suplemento_orden": o["orden"], "numero_edicion": o["numero_edicion"], "fecha_publicacion": o["fecha"],
                                 "url": None, "numero_norma": n["numero_norma"], "titulo": n["titulo"][:200], "emisor_indice": n["emisor_indice"], "estado": "omitida_sin_identificador"})
        o["normas"] = util
    objs = [o for o in objs if o["normas"]]
    if omitidas and not args.solo_listar:
        with open(manifiesto, "a", encoding="utf-8") as fh:
            for f in omitidas:
                fh.write(json.dumps(f, ensure_ascii=False) + chr(10))
    print(f"normas omitidas por no tener número ni título utilizable en el Índice: {len(omitidas)}", flush=True)
    if args.anios:
        anios = {a.strip() for a in args.anios.split(",") if a.strip()}
        objs = [o for o in objs if o["fecha"][:4] in anios]
    print(f"ediciones objetivo (lote {args.lote}): {len(objs)} · normas: {sum(len(o['normas']) for o in objs)}", flush=True)
    cache: dict = {}
    n = 0
    try:
        for o in objs:
            if args.max is not None and n >= args.max:
                break
            if args.solo_listar:
                url, card = url_edicion(reg, o, cache)
                print(f"  {o['fecha']} {o['tipo_edicion']:16} {o['orden'] or '':>1} RO {o['numero_edicion']:>5} · {len(o['normas'])} norma(s) · {'URL ok' if url else 'SIN URL'} · "
                      f"{card['paginas'] if card else '?'} pág.", flush=True)
                continue
            n += 1
            filas = procesar_edicion(reg, o, cache, reg.salida, manifiesto)
            for f in filas:
                print(f"  {o['fecha']} RO {o['numero_edicion']}{'S' + str(o['orden']) if o['orden'] else ''}: {f.get('numero_norma', '')[:26]:26} → {f['estado']}"
                      f"{' págs ' + str(f['paginas_extraidas']) + ' de ' + str(f['paginas_edicion']) if f.get('paginas_extraidas') else ''}", flush=True)
    except Bloqueado as e:
        reg.cli.registrar("detenido", motivo=str(e))
        print("DETENIDO:", e)
    reg.cli.registrar("fin_ediciones", peticiones=reg.cli.n_peticiones)
    print(f"peticiones: {reg.cli.n_peticiones}")


if __name__ == "__main__":
    main()
