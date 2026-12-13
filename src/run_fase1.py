"""Fase 1 — inventario, segmentación, heurística modal y casi-duplicados del corpus (local + scraping ARCOTEL + OCR).

Uso (desde la raíz del proyecto):  python -m src.run_fase1   [--solo-reporte]
Reanudable: la extracción de texto se cachea por hash de archivo (data/interim/cache_extraccion) y el OCR también
(data/interim/ocr; se genera con `python -m src.corpus.ocr`). Nada de esto genera etiquetas: heur_* es solo para
estimar distribuciones.

Acto normativo (definición de la autora): ley, reglamento, resolución, acuerdo ministerial o norma técnica; si es una
resolución, de alcance general (no un acto para una entidad concreta ni una decisión interna). Candidato de test:
fragmento de un acto normativo, con fecha de publicación posterior a T2, que sobrevive a la deduplicación contra TODO el
material anterior a T2 (telecom fechado, dominio general y documentos sin fecha) y contra sí mismo.

Split: telecom se corta por fecha (train/val/test); general NO tiene corte temporal y se divide por función y por documento
(aux_train / gold_ood). Ninguna tabla mezcla dominios.
"""
from __future__ import annotations

import collections
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .config import cargar
from .corpus.acto import FORMAS_NORMATIVAS, REGLAS_VERBO, clasificar_alcance, es_acto_normativo, forma_acto
from .corpus.confidencial import exigir_citables, ids_confidenciales, solo_citables
from .corpus.descartados import CRITERIO, describir
from .corpus.extraccion import diagnostico, extraer_pdf, sha256_archivo
from .corpus.limpieza import construir_texto_limpio
from .corpus.metadatos import emisor_enumerado, extraer_metadatos
from .corpus.ro_match import claves, emparejar, entradas_con_documento, es_interna_por_indice, indexar_normas
from .corpus.ocr import cargar_cache, estado_ocr, fusionar
from .dedup.casi_duplicados import agrupar
from .guard import autorizar_test
from .segment.heuristica_modal import detectar
from .segment.segmentador import es_candidato, segmentar


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ utilidades
def periodo_de_rango(lo, hi, T1, T2) -> str:
    """train si todo el rango <= T1; test si todo >= T2; val si cae entre ambos; ambiguo si cruza un corte."""
    if pd.isna(lo):
        return "sin_fecha"
    T1t, T2t = pd.Timestamp(T1), pd.Timestamp(T2)
    if hi <= T1t:
        return "train"
    if lo >= T2t:
        return "test"
    if lo > T1t and hi < T2t:
        return "val"
    return "ambiguo"


def cargar_tokenizador(cfg_seg: dict):
    """(contar, lote, descripcion). Cuenta con cada tokenizador real y devuelve el MAYOR conteo."""
    cargados, desc = [], []
    for t in cfg_seg["tokenizers"]:
        try:
            from huggingface_hub import hf_hub_download
            if t["tipo"] == "tokenizer_json":
                from tokenizers import Tokenizer
                tk = Tokenizer.from_file(hf_hub_download(t["nombre"], "tokenizer.json"))
                cargados.append(lambda ts, tk=tk: [len(e.ids) for e in tk.encode_batch(ts, add_special_tokens=False)])
            else:
                from tokenizers.implementations import ByteLevelBPETokenizer
                tk = ByteLevelBPETokenizer(hf_hub_download(t["nombre"], "vocab.json"), hf_hub_download(t["nombre"], "merges.txt"))
                cargados.append(lambda ts, tk=tk: [len(e.ids) for e in tk.encode_batch(ts)])
            desc.append(f"{t['nombre']} (real)")
        except Exception as e:
            log(f"[aviso] tokenizador {t['nombre']} no disponible ({type(e).__name__}: {str(e)[:80]})")
    if cargados:
        def lote(ts: list[str]) -> list[int]:
            out: list[int] = []
            for i in range(0, len(ts), 2000):
                trozo = ts[i:i + 2000]
                out += [max(v) for v in zip(*(c(trozo) for c in cargados))]
            return out
        return (lambda t: lote([t])[0]), lote, "máximo de " + " y ".join(desc)
    k = cfg_seg["chars_por_token_aprox"]
    log(f"[aviso] ningún tokenizador disponible; se usa aprox. {k} chars/token")
    return (lambda t: math.ceil(len(t) / k)), (lambda ts: [math.ceil(len(t) / k) for t in ts]), f"APROXIMADO {k} chars/token (sin tokenizadores)"


def _base_fuente(cfg: dict, f: dict) -> Path:
    base = Path(f["ruta"])
    return base if base.is_absolute() else cfg["_raiz"] / base


def enumerar(cfg: dict) -> list[dict]:
    filas = []
    for nombre, f in cfg["fuentes"].items():
        if not f.get("activo"):
            log(f"[omitido] fuente '{nombre}' inactiva: {' '.join(str(f.get('estado', '')).split())[:90]}")
            continue
        base = _base_fuente(cfg, f)
        if not base.exists():
            log(f"[aviso] fuente '{nombre}': no existe {base}")
            continue
        excluir = set(f.get("excluir", []))
        permitidos = None
        if f.get("manifiesto"):       # fuente con manifiesto (extractos del RO): solo los archivos que el manifiesto da por extraídos, nunca uno a medio escribir
            mf = Path(f["manifiesto"]) if Path(f["manifiesto"]).is_absolute() else cfg["_raiz"] / f["manifiesto"]
            permitidos = {r["archivo"].split("/")[-1] for r in (json.loads(ln) for ln in mf.read_text(encoding="utf-8").splitlines() if ln.strip())
                          if r.get("estado") in ("ok", "revisar")} if mf.exists() else set()
        for ruta in sorted(base.rglob("*")):
            if not ruta.is_file() or ruta.name.startswith("~$") or (permitidos is not None and ruta.name not in permitidos):
                continue
            rel = ruta.relative_to(base)
            if rel.parts[0] in excluir or ruta.name in excluir:
                continue
            filas.append({"dominio": f["dominio"], "fuente": nombre, "origen": f.get("origen", "documentacion_local"),
                          "ruta": ruta, "ruta_relativa": str(rel), "subcarpeta": "" if str(rel.parent) == "." else str(rel.parent),
                          "nombre": ruta.name, "ext": ruta.suffix.lower(), "tam_bytes": ruta.stat().st_size})
    return filas


def cargar_manifiesto(cfg: dict) -> dict[str, dict]:
    """Filas ok del manifiesto del scraper, por ruta relativa dentro de data/raw/arcotel."""
    f = cfg["fuentes"].get("telecom_arcotel_web")
    ruta = _base_fuente(cfg, f) / "manifiesto.jsonl" if f else None
    if not ruta or not ruta.exists():
        return {}
    out = {}
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if linea.strip():
            r = json.loads(linea)
            if r.get("estado") == "ok":
                out[r["ruta_local"].replace("\\", "/")] = r
    return out


def cargar_manifiesto_ro(cfg: dict) -> dict[str, dict]:
    """Filas ok/revisar del manifiesto de extractos del Registro Oficial, por nombre de archivo (emisor del Índice, número de la norma, edición)."""
    f = cfg["fuentes"].get("telecom_registro_oficial")
    if not f or not f.get("manifiesto"):
        return {}
    ruta = Path(f["manifiesto"]) if Path(f["manifiesto"]).is_absolute() else cfg["_raiz"] / f["manifiesto"]
    if not ruta.exists():
        return {}
    filas = (json.loads(ln) for ln in ruta.read_text(encoding="utf-8").splitlines() if ln.strip())
    return {r["archivo"].split("/")[-1]: r for r in filas if r.get("estado") in ("ok", "revisar") and r.get("archivo")}


def md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(sin filas)_\n"
    cab = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    filas = ["| " + " | ".join("" if pd.isna(v) else (f"{v:,}".replace(",", " ") if isinstance(v, (int, np.integer)) else str(v))
                              for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([cab, sep] + filas) + "\n"


# ------------------------------------------------------------------ pasos
def _rutas(cfg) -> tuple[Path, Path, Path]:
    """(interim, reports, interim_base). Sin variable de entorno, todo sigue como siempre (data/interim, reports). Con NLP_SALIDA_VERSION=v2 las SALIDAS van a
    data/interim_v2 y reports_v2 y las versiones anteriores no se tocan; la caché de extracción y de OCR (direccionadas por hash del PDF) se leen de data/interim."""
    raiz: Path = cfg["_raiz"]
    v = os.environ.get("NLP_SALIDA_VERSION", "").strip()
    sufijo = f"_{v}" if v else ""
    return raiz / "data" / f"interim{sufijo}", raiz / f"reports{sufijo}", raiz / "data" / "interim"


def congelar_splits(docs: pd.DataFrame, rep: Path) -> pd.DataFrame:
    """Con NLP_SPLITS_CONGELADOS_DE=<inventario_docs.parquet de otra versión>, los documentos presentes en ambas versiones (mismo SHA-256 del PDF) conservan el split de esa versión.
    Sirve para que un corpus v2 difiera del v1 solo en el texto: corregir la limpieza cambia el texto, y con él la deduplicación y la elección de gold_ood, pero la pertenencia a test,
    val y gold_ood ya está decidida (la muestra congelada y el piloto salen de ahí). Las diferencias que se evitan quedan en `splits_congelados_diferencias.csv`."""
    ruta = os.environ.get("NLP_SPLITS_CONGELADOS_DE", "").strip()
    if not ruta:
        return docs
    previo = pd.read_parquet(ruta)
    previo = previo[previo.doc_id.notna() & previo.split.notna()].drop_duplicates("sha256").set_index("sha256").split
    nuevo = docs.sha256.map(previo)
    aplica = docs.doc_id.notna() & nuevo.notna()
    cambia = aplica & (docs.split.fillna("") != nuevo.fillna(""))
    reg = docs.loc[cambia, ["doc_id", "nombre"]].assign(split_calculado_en_v2=docs.loc[cambia, "split"], split_congelado_de_v1=nuevo[cambia])
    reg.to_csv(rep / "splits_congelados_diferencias.csv", index=False, encoding="utf-8-sig")
    log(f"splits congelados desde {ruta}: {int(aplica.sum())} documentos; el cálculo de v2 habría movido {int(cambia.sum())} (ver reports_v2/splits_congelados_diferencias.csv)")
    docs.loc[aplica, "split"] = nuevo[aplica]
    return docs


def procesar_corpus(cfg, contar, lote):
    raiz: Path = cfg["_raiz"]
    interim, _, interim_base = _rutas(cfg)
    (interim / "textos").mkdir(parents=True, exist_ok=True)
    hoy: dt.date = cfg["fecha_corrida"]
    seg = cfg["segmentacion"]
    limite = seg["max_tokens_encoder"] - seg["margen_tokens"]
    manifiesto = cargar_manifiesto(cfg)
    manifiesto_ro = cargar_manifiesto_ro(cfg)
    umbral_ocr = cfg["ocr"]["umbral_confianza_media_doc"]

    def contar_rapido(t: str) -> int:      # si mide <= limite caracteres, no puede pasar de limite tokens
        return len(t) if len(t) <= limite else contar(t)

    filas = enumerar(cfg)
    log(f"archivos encontrados: {len(filas)} (manifiesto del scraper: {len(manifiesto)} PDF)")
    docs, frags, vistos = [], [], {}
    t0 = time.time()
    for i, f in enumerate(filas, start=1):
        t_doc = time.time()
        d = {k: v for k, v in f.items() if k != "ruta"}
        d["ruta_absoluta"] = str(f["ruta"])
        if f["ext"] not in cfg["extraccion"]["extensiones_procesadas"]:
            d.update(procesado=False, motivo_no_procesado="formato_fuera_de_alcance (solo PDF)")
            docs.append(d)
            continue
        sha = sha256_archivo(f["ruta"])
        d["sha256"] = sha
        if sha in vistos:
            d.update(procesado=True, doc_id=None, duplicado_exacto_de=vistos[sha], estado_texto="duplicado_exacto")
            docs.append(d)
            continue
        doc_id = f"{f['dominio'][:3]}-{sha[:10]}"
        vistos[sha] = doc_id
        d.update(doc_id=doc_id, procesado=True, duplicado_exacto_de="")
        ext = extraer_pdf(f["ruta"], sha, interim_base / "cache_extraccion")
        nativas = ext["paginas"]
        if ext["error"]:
            d.update(estado_texto="error_apertura", requiere_ocr=False, motivo_no_procesado=ext["error"])
            docs.append(d)
            continue
        d.update(diagnostico(nativas, cfg["extraccion"], ext.get("imagen_max")))        # diagnóstico del texto NATIVO
        # OCR (si se ejecutó para este PDF): las páginas escaneadas se leen por OCR; el resto queda nativo
        res_ocr = cargar_cache(sha, interim_base / "ocr")
        d["ocr_estado"] = estado_ocr(res_ocr, umbral_ocr) if res_ocr else ("pendiente" if d["requiere_ocr"] else "no_aplica")
        paginas, origen_pag, conf_pag = nativas, ["nativo"] * len(nativas), [None] * len(nativas)
        if res_ocr and d["ocr_estado"] == "aplicado":
            paginas, origen_pag = fusionar(nativas, res_ocr)
            conf_pag = [p["conf_media"] for p in res_ocr["paginas"]]
        if res_ocr and res_ocr.get("n_paginas_ocr"):
            pp = [p for p in res_ocr["paginas"] if p["origen"] == "ocr"]
            crit = [c for p in pp for c in p["criticas"]]
            d.update(ocr_conf_media=res_ocr["conf_media_doc"], ocr_conf_min_pagina=min(p["conf_media"] for p in pp),
                     ocr_criticas_modal=sum(c["tipo"] == "modal/negación" for c in crit), ocr_criticas_cifra=sum(c["tipo"] == "cifra" for c in crit),
                     ocr_motor=res_ocr["motor"])
        d["texto_origen"] = "ocr" if "ocr" in origen_pag else "nativo"
        d["paginas_ocr"] = origen_pag.count("ocr")
        d["estado_texto_efectivo"] = (diagnostico(paginas, cfg["extraccion"], [0.0] * len(paginas))["estado_texto"]
                                      if d["ocr_estado"] == "aplicado" else d["estado_texto"])
        if d["ocr_estado"] == "baja_confianza":
            # Se marca y se reporta; el OCR de baja confianza NO se usa. Si el documento es sobre todo escaneado, no queda texto
            # fiable y se descarta entero; si es sobre todo nativo (p. ej. 3 páginas escaneadas de 159), se conserva su texto
            # nativo y solo se descartan esas páginas.
            frac_ocr = res_ocr["n_paginas_ocr"] / max(1, len(nativas))
            d["ocr_paginas_descartadas"] = res_ocr["n_paginas_ocr"]
            if frac_ocr > cfg["ocr"]["frac_paginas_ocr_descarta_documento"]:
                d["motivo_no_procesado"] = "ocr_baja_confianza"
                d["estado_texto_efectivo"] = "sin_texto"
        d.update(extraer_metadatos(f["nombre"], f["subcarpeta"], paginas, hoy))
        m = manifiesto.get(f["ruta_relativa"].replace("\\", "/")) if f["origen"] == "scraping_arcotel" else None
        if m:      # metadata del scraper (fecha en el sitio, clase y subtipo del acto); el texto manda para las fechas
            d.update(man_url=m["url"], man_numero=m["numero"], man_emisor=m["emisor"], man_clase=m["clase"],
                     subtipo_scraping=m.get("subtipo"), fecha_publicacion_sitio=m["fecha_publicacion_sitio"],
                     fecha_descarga=m["fecha_descarga"])
            if not d.get("numero"):
                d["numero"] = m["numero"]
            if d.get("emisor") in (None, "desconocido"):
                d["emisor"] = m["emisor"]
        mr = manifiesto_ro.get(f["nombre"]) if f["origen"] == "registro_oficial" else None
        if mr:     # extracto del RO: el emisor sale del número de la norma (ARCOTEL-… / MINTEL-…) y, si el número no lo dice, del encabezado del Índice; nunca de las citas del texto.
            # (El Índice a veces pone una norma de ARCOTEL bajo el encabezado de MINTEL: el número manda.)
            emi_num = {"ARCOTEL": "ARCOTEL", "MINTEL": "MINTEL"}.get(next((k[0].split("-")[0] for k in claves(mr.get("numero_norma") or "")), ""))
            emi = emi_num or mr.get("emisor_indice")
            d.update(man_url=mr.get("url"), man_numero=mr.get("numero_norma"), man_emisor=emi, ro_edicion_extracto=mr.get("numero_edicion"),
                     ro_titulo_manifiesto=mr.get("titulo"))
            if emi in ("ARCOTEL", "MINTEL"):
                d["emisor"] = emi
            if not d.get("numero"):
                d["numero"] = mr.get("numero_norma")
        n_frag = n_cand = 0
        if d["estado_texto_efectivo"] in ("con_texto", "parcial"):
            texto, mapa = construir_texto_limpio(paginas)
            (interim / "textos" / f"{doc_id}.txt").write_text(texto, encoding="utf-8")
            d["n_caracteres_limpios"] = len(texto)
            d.update(clasificar_alcance(texto))
            for orden, fr in enumerate(segmentar(texto, mapa, contar_rapido, seg["max_tokens_encoder"], seg["margen_tokens"])):
                ok, motivo = es_candidato(fr["texto"], seg["min_caracteres"], seg["min_palabras"])
                pg = (fr["pagina"] or 1) - 1
                fr.update(doc_id=doc_id, dominio=f["dominio"], orden=orden,
                          frag_id=f"{doc_id}:{orden:05d}",
                          lead_in_id=(f"{doc_id}:{fr['lead_in_ord']:05d}" if fr["lead_in_ord"] is not None else None),
                          n_palabras=len(fr["texto"].split()), candidato=ok, motivo_descarte=motivo,
                          texto_origen=origen_pag[pg] if pg < len(origen_pag) else "nativo",
                          ocr_conf_pagina=conf_pag[pg] if pg < len(conf_pag) else None)
                fr["requiere_revision_visual"] = fr["texto_origen"] == "ocr"       # ningún fragmento OCR entra al gold sin ella
                fr["revision_visual_ok"] = False
                fr.update(detectar(fr["texto"]) if ok else
                          {"heur_modal": "", "heur_n_clases": 0, "heur_marcadores": "", "heur_tarea_b": False})
                fr.pop("lead_in_ord", None)
                frags.append(fr)
                n_frag += 1
                n_cand += ok
        d["n_fragmentos"], d["n_candidatos"] = n_frag, n_cand
        docs.append(d)
        if time.time() - t_doc > 20:
            log(f"  [lento] {f['nombre'][:70]}: {time.time() - t_doc:.0f}s")
        if i % 50 == 0:
            log(f"  {i}/{len(filas)} archivos · {len(frags):,} fragmentos · {time.time() - t0:.0f}s")
    log(f"extracción y segmentación: {time.time() - t0:.0f}s")
    return pd.DataFrame(docs), pd.DataFrame(frags)


def _clase_acto(r) -> str | None:
    """Clase descriptiva de las resoluciones descargadas de ARCOTEL, por su TEXTO (autoridad que firma)."""
    if r.origen != "scraping_arcotel":
        return None
    n = str(r.nombre).lower()
    if "extracto" in n:
        return "extracto_de_resolucion"
    if "anexo" in n:
        return "anexo_tecnico"
    if r.get("man_clase") == "directorio":
        return "normativo_directorio"
    aut = r.get("autoridad_emisora")
    if aut == "direccion_ejecutiva":
        return "normativo_ejecutivo"
    if aut == "coord_juridica":
        return "acto_individual_juridico"
    if aut == "admin_financiera" or r.get("subtipo_scraping") == "administrativa_interna":
        return "administrativo_interno"
    return "sin_clasificar"


def aplicar_overrides(docs: pd.DataFrame, overrides: list[dict] | None) -> pd.DataFrame:
    """Correcciones manuales y documentadas (config.yaml: overrides_inventario) sobre lo que el pipeline detectó mal.
    Cada una nombra el archivo, los campos que cambia y el motivo; queda constancia en la columna `override_nota`."""
    docs = docs.copy()
    if "override_nota" not in docs:
        docs["override_nota"] = None
    for o in overrides or []:
        m = docs.nombre == o["archivo"]
        if not m.any():                       # un override que no encuentra su archivo es un error de config, no algo que ignorar
            raise ValueError(f"overrides_inventario: no hay ningún archivo llamado {o['archivo']!r}")
        for campo, valor in o["campos"].items():
            docs.loc[m, campo] = valor
        docs.loc[m, "override_nota"] = o["motivo"]
    return docs


_NOMBRE_TELECOM = re.compile(r"TELECOM|RADIODIF|ARCOTEL|MINTEL|CONATEL|SENATEL|SUPERTEL|ESPECTRO")
_NOMBRE_GENERAL = re.compile(r"SERCOP|CONTRATACION|CONTROL INTERNO|CONTRALORIA|IMPUESTO A LA RENTA|PROPIEDAD HORIZONTAL|ESTADO.EXCEPCION|"
                             r"COMPETITIVIDAD ENERGETICA|\bRUC\b")
_EMISORES_LEY_GENERAL = ["ASAMBLEA NACIONAL", "PRESIDENCIA DE LA REPUBLICA", "CORTE NACIONAL DE JUSTICIA", "CORTE CONSTITUCIONAL"]


def asignar_dominio(docs: pd.DataFrame) -> pd.DataFrame:
    """Dominio: la carpeta de origen es el punto de partida y solo se cambia con evidencia (un documento sin texto, p. ej. un escaneo aún sin
    OCR, NO tiene evidencia y conserva su carpeta). competencia = SCE y su normativa de poder de mercado; de telecom a general = códigos y leyes
    generales (Constitución, COIP, COOTAD, contratación pública…), SUPERCIAS/SRI y controles generales; de general a telecom = el nombre del archivo
    dice telecomunicaciones, radiodifusión, ARCOTEL, etc. Se conserva `dominio_origen`; `reports/cambios_de_dominio.csv` lista todo lo que cambió."""
    docs = docs.copy()
    if "dominio_origen" not in docs:
        docs["dominio_origen"] = docs["dominio"]
    for c in ("tema_telecom", "tema_competencia"):
        if c not in docs:
            docs[c] = False
    emi = docs.emisor_detalle.fillna("desconocido")
    tema_comp = docs.tema_competencia.fillna(False).astype(bool)
    tema_tel = docs.tema_telecom.fillna(False).astype(bool)
    # NFD + mayúsculas + "_"/"-" a espacio: "Acuerdo_004-CG-2023__Normas_de_Control_Interno.pdf" debe reconocer "CONTROL INTERNO" igual que
    # "NORMAS DE CONTROL INTERNO.pdf" — antes de esta normalización el guion bajo lo impedía y el documento se quedaba en "telecom" por su
    # carpeta de origen sin más evidencia que esa (hallazgo de la autora, 2026-09-22: contaminaba el periodo de validación del Escenario 3).
    nombre = docs.nombre.fillna("").map(lambda s: "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn").upper()).str.replace(r"[_\-]+", " ", regex=True)
    origen = docs["dominio_origen"]
    con_texto = docs.n_candidatos.fillna(0) > 0 if "n_candidatos" in docs else pd.Series(False, index=docs.index)
    jer = docs.jerarquia if "jerarquia" in docs else pd.Series("", index=docs.index)
    regulador_sector = emi.isin(["ARCOTEL", "MINTEL", "CONATEL", "SENATEL", "SUPERTEL"])       # un regulador de telecom no publica normativa de competencia
    a_competencia = (emi == "SCE") | (tema_comp & ~regulador_sector)
    # de telecom a general: solo con evidencia, y nunca lo que dice telecomunicaciones en el nombre ni lo que emite ARCOTEL/MINTEL
    a_general = (origen == "telecom") & ~nombre.str.contains(_NOMBRE_TELECOM.pattern) & ~emi.isin(["ARCOTEL", "MINTEL"]) & (
        emi.isin(["SUPERCIAS", "SRI"]) | (jer == "constitucion") | nombre.str.contains(_NOMBRE_GENERAL.pattern) |
        (emi.isin(_EMISORES_LEY_GENERAL) & ~tema_tel & con_texto))
    a_telecom = (origen == "general") & nombre.str.contains(_NOMBRE_TELECOM.pattern)
    nuevo = np.select([a_competencia, a_general, a_telecom], ["competencia", "general", "telecom"], default=origen)
    procesable = docs.doc_id.notna() if "doc_id" in docs else pd.Series(True, index=docs.index)
    docs["dominio"] = np.where(procesable, nuevo, origen)
    return docs


def motivo_exclusion(docs: pd.DataFrame, ventana_desde) -> pd.Series:
    """Motivo por el que un documento NO entra al corpus (None si entra). Evidencia positiva de que no es acto normativo o de que es
    del régimen anterior a la LOT. Sin evidencia (alcance indeterminado, tipo no reconocido) el documento se conserva y se marca."""
    v = pd.Timestamp(ventana_desde)
    # Solo telecom: el criterio "régimen anterior a la LOT" es específico del régimen de telecomunicaciones que la LOT (2015-02-18)
    # derogó — no aplica a `competencia`, cuya norma marco (LORCPM, 2011) sigue vigente y no fue tocada por la LOT (decisión de la
    # autora, 2026-09-22; antes esto excluía la LORCPM del corpus por error).
    sector = docs.dominio == "telecom"
    lo_c = docs.lo_c if "lo_c" in docs else pd.Series(pd.NaT, index=docs.index)
    hi_a = docs.hi_a if "hi_a" in docs else pd.Series(pd.NaT, index=docs.index)
    nivel = docs.nivel_fecha if "nivel_fecha" in docs else pd.Series("ninguna", index=docs.index)
    forma_res = docs.forma_acto.isin(["resolucion", "norma_tecnica", "acuerdo_ministerial"])
    alc = docs.alcance_acto
    tipo = docs.tipo_documento
    clase = docs.clase_acto if "clase_acto" in docs else pd.Series(None, index=docs.index)
    condiciones = [
        sector & (((nivel == "completa") & (lo_c < v)) | ((nivel == "anio") & (hi_a < v))),
        tipo == "sentencia", tipo == "informe_o_presentacion", tipo == "proyecto_normativo", tipo == "titulo_habilitante",
        clase == "extracto_de_resolucion",
        forma_res & (alc == "individual"), forma_res & (alc == "administrativo"),
    ]
    motivos = [f"regimen_anterior_a_la_LOT (publicado antes del {v:%Y-%m-%d})",
               "sentencia (no es acto normativo)", "informe, presentación, guía o estudio (no es acto normativo)",
               "proyecto o borrador normativo (no es acto normativo)", "título habilitante (acto individual)",
               "extracto de resolución (resumen de la parte resolutiva; no trae el texto de la norma)",
               "acto individual (recurso, trámite de un proceso, habilitación, sanción)",
               "acto administrativo interno (presupuesto, POA, PAC, contratación, actas, delegaciones)"]
    out = pd.Series(np.select(condiciones, motivos, default=""), index=docs.index).replace("", None)
    return out.where(docs.doc_id.notna() if "doc_id" in docs else True)


def _es_de_tabla(texto: str, razon_digitos: float, nums_por_palabra: float) -> bool:
    sin_espacios = "".join(texto.split())
    palabras = texto.split()
    if not sin_espacios or not palabras:
        return False
    digitos = sum(c.isdigit() for c in sin_espacios) / len(sin_espacios)
    numericas = sum(1 for w in palabras if re.fullmatch(r"[\d.,\-–/%$()]+", w)) / len(palabras)
    return digitos >= razon_digitos or numericas >= nums_por_palabra


def marcar_tabulares(docs: pd.DataFrame, frags: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Documentos predominantemente tabulares (planes de frecuencias, anexos de tarifas, catálogos técnicos): densidad deóntica baja y
    alto riesgo de error de OCR en cifras. Van a aux_train y no al gold. Además calcula el pool del gold:
    pool_gold = acto normativo, no interno, no excluido, no forzado a aux_train y no tabular (ni anexo)."""
    docs = docs.copy()
    t = cfg["tabular"]
    cand = frags[frags.candidato]
    tabla = cand.texto.map(lambda x: _es_de_tabla(x, t["razon_digitos_min"], t["numeros_por_palabra_min"]))
    g = tabla.groupby(cand.doc_id)
    frac, n = g.mean(), g.size()
    docs["frac_tabular"] = docs.doc_id.map(frac)
    docs["es_tabular"] = (docs.doc_id.map(n).fillna(0) >= t["min_fragmentos"]) & (docs.frac_tabular.fillna(0) >= t["fraccion_fragmentos_min"])
    docs["es_anexo"] = docs.clase_acto.isin(["anexo_tecnico"]) | (docs.tipo_documento == "formulario_o_anexo")
    forzado = docs.destino_forzado.notna() if "destino_forzado" in docs else pd.Series(False, index=docs.index)
    base = (docs.acto_normativo & docs.excluido_motivo.isna() & ~forzado & ~docs.es_tabular & ~docs.es_anexo)
    docs["pool_gold"] = base & ~docs.norma_interna
    docs["pool_gold_con_internas"] = base
    return docs


def preparar_docs(docs: pd.DataFrame, T1, T2, overrides: list[dict] | None = None, cfg: dict | None = None,
                  ro_normas: list[dict] | None = None) -> pd.DataFrame:
    """Fechas, rango de fechas, forma/alcance del acto, emisor, dominio y motivo de exclusión. El split final lo fija asignar_splits().
    Un override de `overrides_inventario` que fuerza `dominio` debe usar el campo `dominio_forzado` (no `dominio` directo): asignar_dominio()
    corre DESPUÉS de aplicar_overrides() y recalcularía cualquier `dominio:` puesto ahí por su cuenta, igual que `destino_forzado`/
    `excluido_forzado` se aplican después de sus respectivos cálculos por el mismo motivo."""
    docs = docs.copy()
    for c in ("fecha_efectiva", "fecha_ro", "fecha_expedicion", "fecha_nombre_archivo", "fecha_ultima_modificacion",
              "fecha_publicacion_sitio"):
        docs[c] = pd.to_datetime(docs[c]) if c in docs else pd.NaT
    for c, v in (("anio_efectivo", np.nan), ("anio_fuente", ""), ("subtipo_scraping", None), ("alcance_acto", None),
                 ("verbo_operativo", None), ("menciona_norma_tecnica", False), ("ocr_estado", "no_aplica"), ("texto_origen", "nativo"),
                 ("regla_alcance", None), ("norma_interna", False)):
        if c not in docs:
            docs[c] = v
    docs["fecha_publicacion"] = docs.fecha_ro.where(docs.fecha_ro_confianza == "alta")
    # Último recurso para las resoluciones de ARCOTEL sin fecha legible en el texto: la fecha de subida al sitio, pero
    # SOLO si no contradice el año del propio nombre/número del acto (una resolución de 2023 subida en 2025 no es de 2025).
    anio_man = pd.to_numeric(docs.man_numero.astype(str).str.extract(r"(20\d{2})")[0], errors="coerce") if "man_numero" in docs else np.nan
    anio_propio = pd.to_numeric(docs.anio_nombre_archivo, errors="coerce").fillna(anio_man) if "anio_nombre_archivo" in docs else anio_man
    sin_fecha = docs.fecha_efectiva.isna() & docs.fecha_publicacion_sitio.notna()
    consistente = anio_propio.isna() | (anio_propio == docs.fecha_publicacion_sitio.dt.year)
    m = sin_fecha & consistente
    docs.loc[m, "fecha_efectiva_fuente"] = "sitio_arcotel"
    docs.loc[m, "anio_fuente"] = "fecha_completa"
    docs.loc[m, "fecha_efectiva"] = docs.loc[m, "fecha_publicacion_sitio"]
    docs.loc[m, "anio_efectivo"] = docs.loc[m, "fecha_publicacion_sitio"].dt.year
    m2 = sin_fecha & ~consistente
    docs.loc[m2, "anio_efectivo"] = anio_propio[m2]
    docs.loc[m2, "anio_fuente"] = "nombre_o_numero_del_acto"
    # Fecha canónica: la fecha de publicación oficial del Índice Mensual del Registro Oficial manda sobre cualquier otra fuente.
    if "fecha_efectiva_fuente" not in docs:
        docs["fecha_efectiva_fuente"] = None
    docs["fecha_previa_a_ro"], docs["fuente_previa_a_ro"] = docs.fecha_efectiva, docs.fecha_efectiva_fuente
    docs["en_indice_ro"], docs["ro_fecha_publicacion"] = False, pd.NaT
    docs["ro_numero_edicion"], docs["ro_tipo_edicion"] = np.nan, None
    docs["ro_conflicto"] = None
    for i, e in (emparejar(docs, ro_normas).items() if ro_normas else []):
        f = pd.Timestamp(e["fecha_publicacion"])
        previa = docs.at[i, "fecha_efectiva"]
        # Una norma no se publica antes de firmarse ni más de ~13 meses después: si la fecha del Índice lo contradice, el emparejamiento por número
        # es dudoso (p. ej. la numeración del Directorio se repite entre sesiones); no se corrige y queda registrado para revisión.
        if pd.notna(previa) and (f < previa or (f - previa).days > 400):
            docs.at[i, "ro_conflicto"] = f"RO {f:%Y-%m-%d} (ed. {e.get('numero_edicion')}) vs fecha del documento {previa:%Y-%m-%d}"
            continue
        docs.at[i, "en_indice_ro"], docs.at[i, "ro_fecha_publicacion"] = True, f
        docs.at[i, "ro_numero_edicion"], docs.at[i, "ro_tipo_edicion"] = e.get("numero_edicion"), e.get("tipo_edicion")
        docs.at[i, "fecha_efectiva"], docs.at[i, "fecha_efectiva_fuente"] = f, "registro_oficial_indice"
        docs.at[i, "anio_efectivo"], docs.at[i, "anio_fuente"] = f.year, "fecha_completa"
    docs.loc[docs.en_indice_ro, "fecha_publicacion"] = docs.loc[docs.en_indice_ro, "ro_fecha_publicacion"]
    docs["clase_acto"] = docs.apply(_clase_acto, axis=1)
    docs["alcance_acto"] = docs.alcance_acto.fillna("indeterminado")
    docs["forma_acto"] = [forma_acto(j, bool(mn)) if isinstance(j, str) else None
                          for j, mn in zip(docs.jerarquia, docs.menciona_norma_tecnica.fillna(False))]
    # Toda resolución descargada del sitio de ARCOTEL es una resolución (o norma técnica): la jerarquía que el texto sugiere
    # por sus citas ("ley ordinaria" en una resolución del Directorio) no cambia la forma del acto.
    man_emisor = docs.man_emisor if "man_emisor" in docs else pd.Series(None, index=docs.index)
    es_web = docs.origen.eq("scraping_arcotel") | (docs.origen.eq("registro_oficial") & man_emisor.fillna("ARCOTEL").eq("ARCOTEL"))     # los extractos del RO de ARCOTEL son resoluciones/normas técnicas por construcción; los de MINTEL (acuerdos, reglamentos) conservan la forma que dice su texto
    docs.loc[es_web, "forma_acto"] = np.where(docs.loc[es_web, "menciona_norma_tecnica"].fillna(False).astype(bool),
                                              "norma_tecnica", "resolucion")
    # Extractos del RO de MINTEL: la forma del acto la dice el Índice («… Acdo. MINTEL-…» = acuerdo ministerial; «… Res. MINTEL-…» = resolución), no las citas del texto (una
    # estrategia expedida por acuerdo mencionaba una ley antes que el acuerdo y salía como «otro instrumento»).
    tit = docs.ro_titulo_manifiesto if "ro_titulo_manifiesto" in docs else pd.Series(None, index=docs.index)
    es_mintel_ro = docs.origen.eq("registro_oficial") & man_emisor.eq("MINTEL")
    docs.loc[es_mintel_ro & tit.fillna("").str.contains(r"\bAcdo\.", case=False, regex=True), "forma_acto"] = "acuerdo_ministerial"
    docs.loc[es_mintel_ro & tit.fillna("").str.contains(r"\bRes\.", case=False, regex=True), "forma_acto"] = "resolucion"
    # Norma interna por el Índice: el título dice que es de organización interna (reglamento interno, código o comité de ética, talento humano, fondos rotativos…) o REFORMA una
    # norma citada que lo es (el título de «Se reforma el Acuerdo No. X» no lo dice; el de X sí).
    idx_ro = indexar_normas(ro_normas) if ro_normas else {}
    docs["ro_interna"] = [bool(isinstance(t, str) and es_interna_por_indice({"numero_norma": nn or "", "titulo": t}, idx_ro)) for t, nn in zip(tit, docs.man_numero if "man_numero" in docs else tit)]
    docs = aplicar_overrides(docs, overrides)
    # Un extracto resume la parte resolutiva (no trae el texto de la norma) y un anexo técnico son cuadros: el ACTO puede ser
    # normativo, pero el DOCUMENTO no es texto normativo y no aporta fragmentos candidatos.
    docs["es_extracto"] = docs.clase_acto.isin(["extracto_de_resolucion", "anexo_tecnico"])
    docs["acto_normativo_acto"] = [bool(es_acto_normativo(f, t, a)) if isinstance(f, str) and isinstance(t, str) else False
                                   for f, t, a in zip(docs.forma_acto, docs.tipo_documento, docs.alcance_acto)]
    docs["acto_normativo"] = docs.acto_normativo_acto & ~docs.es_extracto
    docs["norma_interna"] = docs.norma_interna.fillna(False).astype(bool) | (docs.ro_interna & docs.alcance_acto.eq("general"))
    # emisor enumerado (ARCOTEL, MINTEL, SCE, SUPERCIAS, SRI, otro) y dominio por emisor/tema; se conserva el detalle original
    if "emisor_detalle" not in docs:
        docs["emisor_detalle"] = docs["emisor"] if "emisor" in docs else "desconocido"
    docs["emisor"] = docs.emisor_detalle.map(emisor_enumerado)
    # «Norma interna» = reglas de organización de la propia agencia: solo tiene sentido para ARCOTEL/MINTEL (no para el «Régimen Tributario
    # Interno», las «Normas de Control Interno» ni el código de ética de la Policía)
    docs["norma_interna"] = docs.norma_interna & docs.emisor.isin(["ARCOTEL", "MINTEL"])
    docs = asignar_dominio(docs)
    if "dominio_forzado" in docs:            # como destino_forzado/excluido_forzado: se aplica DESPUÉS de asignar_dominio() porque
        m = docs.dominio_forzado.notna()     # aplicar_overrides() corre antes y un `dominio:` directo no sobrevive su recomputación
        docs.loc[m, "dominio"] = docs.loc[m, "dominio_forzado"]
    if "destino_forzado" not in docs:
        docs["destino_forzado"] = None
    lo_a, hi_a, nivel = [], [], []
    for f, a in zip(docs.fecha_efectiva, docs.anio_efectivo):
        if pd.notna(f):
            lo_a.append(f)
            hi_a.append(f)
            nivel.append("completa")
        elif pd.notna(a):
            lo_a.append(pd.Timestamp(int(a), 1, 1))
            hi_a.append(pd.Timestamp(int(a), 12, 31))
            nivel.append("anio")
        else:
            lo_a.append(pd.NaT)
            hi_a.append(pd.NaT)
            nivel.append("ninguna")
    docs["lo_c"], docs["hi_c"] = docs.fecha_efectiva, docs.fecha_efectiva
    docs["lo_a"], docs["hi_a"], docs["nivel_fecha"] = lo_a, hi_a, nivel
    docs["periodo_completa"] = [periodo_de_rango(lo, hi, T1, T2) for lo, hi in zip(docs.lo_c, docs.hi_c)]
    docs["periodo_con_anio"] = [periodo_de_rango(lo, hi, T1, T2) for lo, hi in zip(docs.lo_a, docs.hi_a)]
    es_tel = docs.dominio == "telecom"
    docs["periodo"] = np.where(es_tel, docs.periodo_con_anio, "sin_corte_temporal")
    ventana = (cfg or {}).get("ventana_corpus", {}).get("desde", "2015-02-18")
    docs["excluido_motivo"] = motivo_exclusion(docs, ventana)
    if "excluido_forzado" in docs:            # override: documentos que no deben estar en el corpus aunque no haya otra evidencia (p. ej. documentos internos de un operador)
        m = docs.excluido_forzado.notna()
        docs.loc[m, "excluido_motivo"] = docs.loc[m, "excluido_forzado"]
    if "confidencial" not in docs:
        docs["confidencial"] = False
    docs["confidencial"] = docs.confidencial.fillna(False).astype(bool)
    return docs


def asignar_splits(docs: pd.DataFrame, cand: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Split final por documento. Orden de las reglas (la última que aplica manda):
      1. telecom: por fecha (train / val / test / ambiguo / sin_fecha); competencia y general: sin corte temporal, por documento
         (competencia: train / gold_competencia; general: aux_train / gold_ood).
      2. normas internas de la agencia: aux_train (decisión de la autora 2026-09-21: no cuentan para el umbral ni entran al gold).
      3. documentos tabulares y anexos: aux_train (nunca al gold).
      4. destino forzado por override (p. ej. el Plan Nacional de Frecuencias): el destino indicado.
      5. excluidos (régimen anterior a la LOT, no son acto normativo): excluido."""
    docs = docs.copy()
    con_id = docs.doc_id.notna()
    docs["split"] = None
    docs["split_nota"] = None
    es_tel = con_id & (docs.dominio == "telecom")
    docs.loc[es_tel, "split"] = docs.loc[es_tel, "periodo_con_anio"]
    docs["frac_compartida_con_telecom"] = np.nan
    docs = _split_por_documento(docs, cand, cfg, "competencia", nombre_gold="gold_competencia", nombre_resto="train")
    docs = _split_por_documento(docs, cand, cfg, "general", nombre_gold="gold_ood", nombre_resto="aux_train")
    m = con_id & docs.acto_normativo & docs.norma_interna
    docs.loc[m, "split"] = "aux_train"
    docs.loc[m, "split_nota"] = "norma interna de la agencia: aux_train por decisión de la autora; no cuenta para el umbral ni entra al gold"
    m = con_id & (docs.es_tabular | docs.es_anexo)
    docs.loc[m, "split"] = "aux_train"
    docs.loc[m, "split_nota"] = np.where(docs.loc[m, "es_tabular"], "documento predominantemente tabular: aux_train, nunca al gold", "anexo o formulario: aux_train")
    m = con_id & docs.destino_forzado.notna()
    docs.loc[m, "split"] = docs.loc[m, "destino_forzado"]
    docs.loc[m, "split_nota"] = "destino forzado por decisión de la autora (overrides_inventario)"
    m = con_id & docs.excluido_motivo.notna()
    docs.loc[m, "split"] = "excluido"
    docs.loc[m, "split_nota"] = docs.loc[m, "excluido_motivo"]
    return docs


def _rng_estrato(semilla: int, *clave: str) -> np.random.Generator:
    """RNG propio por estrato, derivado de forma determinista de la semilla base y una clave estable (p. ej. dominio +
    jerarquía) — NO de la posición del estrato en un bucle. Hallazgo de la autora, 2026-09-22: `_split_por_documento()`
    usaba un único `RandomState` compartido, consumido en el orden de iteración de `groupby("jerarquia")` (alfabético);
    agregar o quitar UN documento de un estrato temprano corría cuántos números aleatorios consumía ese estrato y
    reordenaba TODOS los estratos posteriores, aunque sus documentos no tuvieran ninguna relación con el cambio. Con un
    RNG independiente por estrato, un cambio en un estrato nunca puede afectar a otro."""
    digest = hashlib.sha256(("|".join(clave)).encode("utf-8")).digest()[:8]
    return np.random.default_rng(np.random.SeedSequence([int(semilla), int.from_bytes(digest, "big")]))


def _split_por_documento(docs: pd.DataFrame, cand: pd.DataFrame, cfg: dict, dominio: str, nombre_gold: str, nombre_resto: str) -> pd.DataFrame:
    """Dominios sin corte temporal (competencia, general): por función y POR DOCUMENTO (ningún documento aporta fragmentos a los dos
    grupos), estratificado por jerarquía y determinista (semilla). Solo participan los documentos que la reglas posteriores no reasignan.
    Cada estrato (dominio + jerarquía) sortea con su propio RNG derivado (`_rng_estrato`): agregar/quitar un documento de un estrato
    no puede desplazar el sorteo de otro. El orden dentro del estrato es siempre por `doc_id` (`sort_values`), no por el orden de
    llegada de las filas, así que el resultado tampoco depende de en qué orden entraron los documentos al inventario."""
    docs = docs.copy()
    p = next(iter(cfg["dominios"][dominio]["split_por_funcion"].values() if dominio == "competencia" else
                  [cfg["dominios"][dominio]["split_por_funcion"]["gold_ood"]]))
    en_dominio = docs.doc_id.notna() & (docs.dominio == dominio)
    reasignado = (docs.es_tabular | docs.es_anexo | docs.destino_forzado.notna() | docs.excluido_motivo.notna() | (docs.acto_normativo & docs.norma_interna))
    g = docs[en_dominio & (docs.n_candidatos.fillna(0) > 0) & ~reasignado]
    max_comp = p.get("max_frac_compartida_con_telecom", 1.0)
    if dominio == "general":
        grupos_tel = set(cand[cand.dominio == "telecom"].grupo) - {-1}
        cg = cand[cand.dominio == "general"]
        comp = cg.assign(comparte=cg.grupo.isin(grupos_tel)).groupby("doc_id").comparte.mean()
        docs["frac_compartida_con_telecom"] = docs.doc_id.map(comp)
    else:
        docs.loc[en_dominio, "frac_compartida_con_telecom"] = np.nan
    elegibles = g[docs.loc[g.index, "frac_compartida_con_telecom"].fillna(0) <= max_comp]
    gold: list[str] = []
    for jer, sub in elegibles.groupby("jerarquia"):
        n_total = int((g.jerarquia == jer).sum())
        if n_total < p["min_docs_estrato"]:
            continue
        k = max(p.get("min_docs_por_jerarquia", p.get("min_docs", 1)), int(math.ceil(p["fraccion_docs"] * n_total)))
        orden = sub.sort_values("doc_id")
        rng = _rng_estrato(cfg["semilla"], dominio, str(jer))
        gold += orden.iloc[rng.permutation(len(orden))[:k]].doc_id.tolist()
    docs.loc[en_dominio, "split"] = "sin_fragmentos"
    docs.loc[g.index, "split"] = nombre_resto
    docs.loc[docs.doc_id.isin(gold), "split"] = nombre_gold
    return docs


def contar_test_periodo(cand: pd.DataFrame, docs_tel: pd.DataFrame, T2, solo_normas: bool, tier: str, desde=None,
                        solo_normativo: bool = False, solo_dispositivo: bool = False, devolver_ok: bool = False,
                        con_internas: bool = False):
    """Fragmentos candidatos del periodo de test tras deduplicar contra TODO el material anterior a T2.

    tier = 'completa' (solo fecha exacta) o 'anio' (fecha exacta o, en su defecto, el año).
    desde = si se da, solo documentos con fecha completa posterior a esa fecha (subconjunto anti-contaminación).
    solo_normas = solo documentos tipo norma (excluye informes, borradores, sentencias, formularios).
    solo_normativo = solo el POOL del gold: actos normativos (forma normativa y, si es resolución, de alcance general) que no son
        extractos, ni normas internas de la agencia, ni documentos tabulares/anexos, ni están forzados a aux_train, ni excluidos.
    con_internas = suma al pool las normas internas (solo para mostrar cuánto cambiaría si la autora decide contarlas).
    solo_dispositivo = solo la parte dispositiva (sin considerandos ni anexos).
    Deduplicación (por grupos de casi-duplicados) contra: (1) documentos telecom anteriores a T2, (2) el dominio general,
    (3) documentos telecom sin fecha (no se puede probar que sean posteriores) y (4) el propio periodo (se conserva el
    fragmento más antiguo). Cada paso se reporta aparte.
    """
    lo, hi = ("lo_a", "hi_a") if tier == "anio" else ("lo_c", "hi_c")
    T2ts = pd.Timestamp(T2)

    def filtro(df):
        m = df[lo] >= T2ts
        if desde is not None:
            m &= df[lo] > pd.Timestamp(desde)
        if solo_normas:
            m &= df.tipo_documento == "norma"
        if solo_normativo:
            m &= df["pool_gold_con_internas" if con_internas else "pool_gold"].fillna(False).astype(bool)
        return m
    tel = cand[cand.dominio == "telecom"]
    t = tel[filtro(tel)]
    if solo_dispositivo:
        t = t[t.seccion == "dispositivo"]
    t = t.sort_values([lo, "doc_id", "orden"])
    ref_tel = set(tel[tel[hi] < T2ts].grupo) - {-1}
    ref_gen = set(cand[cand.dominio == "general"].grupo) - {-1}
    ref_sf = set(tel[tel[lo].isna()].grupo) - {-1}
    en_grupo = t.grupo >= 0
    d1 = t.grupo.isin(ref_tel) & en_grupo
    d2 = ~d1 & t.grupo.isin(ref_gen) & en_grupo
    d3 = ~d1 & ~d2 & t.grupo.isin(ref_sf) & en_grupo
    resto = t[~(d1 | d2 | d3)]
    dup_int = resto.duplicated(subset="grupo", keep="first") & (resto.grupo >= 0)
    ok = resto[~dup_int]
    d_ok = docs_tel[filtro(docs_tel)]
    res = {
        "docs_en_periodo": int(len(d_ok)),
        "docs_con_fragmentos_restantes": int(ok.doc_id.nunique()),
        "frag_candidatos_antes_dedup": int(len(t)),
        "casi_dup_de_texto_previo_a_T2": int(d1.sum()),
        "casi_dup_de_texto_general": int(d2.sum()),
        "casi_dup_de_texto_sin_fecha": int(d3.sum()),
        "dup_internos_del_periodo": int(dup_int.sum()),
        "frag_restantes": int(len(ok)),
        "restantes_heur_obligacion_o_prohibicion": int(ok.heur_tarea_b.sum()),
        "restantes_con_marcador_deontico": int((ok.heur_modal != "ninguna").sum()),
        "restantes_ocr": int((ok.texto_origen == "ocr").sum()),
        "docs_restantes_ocr": int(ok[ok.texto_origen == "ocr"].doc_id.nunique()),
    }
    return (res, ok) if devolver_ok else res


def embudo(cand: pd.DataFrame, docs_tel: pd.DataFrame, T2) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Embudo del periodo de test con la definición de la autora (fecha completa, dominio telecom). Devuelve (tabla, extras, no_normativos)."""
    T2ts = pd.Timestamp(T2)
    p = cand[(cand.dominio == "telecom") & (cand.lo_c >= T2ts)]
    normativo = p.acto_normativo.fillna(False).astype(bool)
    forma_ok = p.forma_acto.isin(FORMAS_NORMATIVAS) & (p.tipo_documento == "norma")
    pn = p[normativo]
    pool = p[p.pool_gold.fillna(False).astype(bool)]
    disp = pool[pool.seccion == "dispositivo"]
    r5, ok5 = contar_test_periodo(cand, docs_tel, T2, True, "completa", solo_normativo=True, devolver_ok=True)
    r6, ok6 = contar_test_periodo(cand, docs_tel, T2, True, "completa", solo_normativo=True, solo_dispositivo=True, devolver_ok=True)
    interna = pn.norma_interna.fillna(False).astype(bool)
    tab = pn.doc_id.isin(set(docs_tel[docs_tel.es_tabular | docs_tel.es_anexo | docs_tel.destino_forzado.notna()].doc_id)) & ~interna
    ext = p[p.es_extracto.fillna(False).astype(bool)]
    ext_norm = ext[ext.alcance_acto == "general"]
    filas = [
        ("1. Fragmentos candidatos de telecom con fecha ≥ T2 (todos los documentos, incluidos los excluidos del corpus), antes de deduplicar", len(p), p.doc_id.nunique()),
        ("2. … de documentos con forma normativa (ley, reglamento, resolución, acuerdo ministerial, norma técnica)", int(forma_ok.sum()), p[forma_ok].doc_id.nunique()),
        ("3. … de **actos normativos** (forma normativa y, si es resolución, alcance general; sin extractos), antes de deduplicar", len(pn), pn.doc_id.nunique()),
        ("3a. … de ellos, normas **internas** de la agencia: van a aux_train (decisión de la autora), no cuentan para el umbral", int(interna.sum()), pn[interna].doc_id.nunique()),
        ("3b. … de ellos, documentos tabulares, anexos o forzados a aux_train (Plan Nacional de Frecuencias): fuera del gold", int(tab.sum()), pn[tab].doc_id.nunique()),
        ("3c. = **pool del gold** antes de deduplicar", len(pool), pool.doc_id.nunique()),
        ("4. … de la fila 3c, solo la parte dispositiva (sin considerandos ni anexos), antes de deduplicar", len(disp), disp.doc_id.nunique()),
        ("5. Pool del gold **tras deduplicar** contra todo el material anterior a T2", r5["frag_restantes"], ok5.doc_id.nunique()),
        ("6. … de la fila 5, solo la parte dispositiva, tras deduplicar", r6["frag_restantes"], ok6.doc_id.nunique()),
        ("7. De la fila 5, con `texto_origen = ocr` (requieren revisión visual tuya)", r5["restantes_ocr"], r5["docs_restantes_ocr"]),
        ("8. De la fila 6, con `texto_origen = ocr`", r6["restantes_ocr"], r6["docs_restantes_ocr"]),
        ("(fuera) Extractos de actos de alcance general: el acto es normativo pero el documento solo resume la parte resolutiva", len(ext_norm), ext_norm.doc_id.nunique()),
    ]
    tabla = pd.DataFrame(filas, columns=["etapa", "fragmentos", "documentos"])
    nn = p[~normativo].copy()
    nn["motivo"] = np.select(
        [nn.clase_acto == "anexo_tecnico", nn.es_extracto.fillna(False).astype(bool), nn.tipo_documento != "norma",
         ~nn.forma_acto.isin(FORMAS_NORMATIVAS), nn.alcance_acto == "individual", nn.alcance_acto == "administrativo"],
        ["anexo técnico de un acto (cuadros del Plan Nacional de Frecuencias)",
         "extracto de resolución (resumen publicado; no trae el texto de la norma)",
         "no es norma (informe, resumen interno, borrador, sentencia, formulario)", "otro instrumento (constitución, decreto, ordenanza…)",
         "acto individual (recursos, trámites de un proceso, habilitaciones, sanciones…)",
         "acto administrativo interno (presupuesto, POA, PAC, contratación, actas, informes)"],
        default="resolución de alcance indeterminado")
    return tabla, {"r5": r5, "r6": r6, "ok5": ok5, "ok6": ok6}, nn


def _etiqueta_actual(cfg: dict) -> str:
    """'T1/T2 aprobados' cuando cfg['splits']['aprobados'] es true; 'Hipótesis' mientras siga sin fijar."""
    return "T1/T2 aprobados" if cfg["splits"].get("aprobados") else "Hipótesis"


def comparativa_escenarios(cand: pd.DataFrame, docs_tel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Tabla única: T1/T2 actual (aprobado o hipótesis) + los escenarios de la regla (candidatos, documentos, distribución por jerarquía y por emisor)."""
    filas = []
    elegibles_val = docs_tel[docs_tel.excluido_motivo.isna() & ~docs_tel.es_tabular & ~docs_tel.es_anexo & docs_tel.destino_forzado.isna()
                             & ~(docs_tel.acto_normativo & docs_tel.norma_interna)]
    for e in [{"T1": cfg["splits"]["T1"], "T2": cfg["splits"]["T2"], "etq": _etiqueta_actual(cfg)}] +             [dict(x, etq=f"Escenario {i}") for i, x in enumerate(cfg["regla_T2"]["escenarios_si_no_alcanza"], start=1)]:
        T1x, T2x = e["T1"], e["T2"]
        r, ok = contar_test_periodo(cand, docs_tel, T2x, True, "completa", solo_normativo=True, devolver_ok=True)
        rd = contar_test_periodo(cand, docs_tel, T2x, True, "completa", solo_normativo=True, solo_dispositivo=True)
        dist = ok.groupby("forma_acto").agg(f=("frag_id", "count"), d=("doc_id", "nunique"))
        dist_e = ok.groupby("emisor").agg(f=("frag_id", "count"), d=("doc_id", "nunique"))
        fila = {"escenario": e["etq"], "T1": str(T1x), "T2": str(T2x),
                "candidatos (pool, dedup)": r["frag_restantes"],
                "solo parte dispositiva": rd["frag_restantes"], "documentos": ok.doc_id.nunique(), "antes de dedup": r["frag_candidatos_antes_dedup"]}
        for forma in FORMAS_NORMATIVAS:
            fila[forma.replace("_", " ")] = f"{int(dist.f.get(forma, 0))} ({int(dist.d.get(forma, 0))})"
        for emi in ("ARCOTEL", "MINTEL", "otro"):
            fila[f"emisor {emi}"] = f"{int(dist_e.f.get(emi, 0))} ({int(dist_e.d.get(emi, 0))})"
        en_val = [periodo_de_rango(lo, hi, T1x, T2x) == "val" for lo, hi in zip(elegibles_val.lo_a, elegibles_val.hi_a)]
        val = elegibles_val[np.array(en_val, dtype=bool)]
        fila["docs en val"] = int(len(val))
        fila["de ellos, actos normativos"] = int(val.acto_normativo.sum())
        filas.append(fila)
    return pd.DataFrame(filas)


def escenarios_gold(cand: pd.DataFrame, docs_tel: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tamaño del gold de test que cabe en cada escenario de T2 RESPETANDO el tope por documento, y casos por clase deóntica HEURÍSTICA (la etiqueta real la ponen los
    anotadores; la heurística es solo una estimación). Lectura del tope CONFIRMADA por la autora (2026-09-21, 5.ª tanda): tope FIJO de
    `tope_por_documento` fragmentos por documento, sea cual sea el tamaño final del gold (descarta la lectura alternativa «% del gold final»). Cada
    escenario se clasifica además por la cantidad de documentos distintos disponibles en el periodo de test, con el requisito de diversidad mínima
    (`clasificar_por_documentos`, `regla_gold.minimo_documentos_gold`). Devuelve (tabla de tamaños, tabla de clases). No fija T1/T2."""
    from .sampling.muestreo_test import CLASES, aplicar_revision_visual, capacidad, clasificar_por_documentos, estado_regla, seleccionar, separar_ocr_pendiente
    m = cfg["muestreo"]
    rg = m["regla_gold"]
    objetivo, piso, minimo = int(rg["objetivo"]), int(rg["piso"]), int(rg["minimo_por_clase_para_ic"])
    min_docs_pleno, min_docs_limite = int(rg["documentos_para_objetivo_pleno"]), int(rg["minimo_documentos_gold"])
    tope_fijo = int(m["tope_por_documento"])
    elegibles_val = docs_tel[docs_tel.excluido_motivo.isna() & ~docs_tel.es_tabular & ~docs_tel.es_anexo & docs_tel.destino_forzado.isna()
                             & ~(docs_tel.acto_normativo & docs_tel.norma_interna)]
    lista = [{"T1": cfg["splits"]["T1"], "T2": cfg["splits"]["T2"], "etq": _etiqueta_actual(cfg)}]
    lista += [dict(x, etq=f"Escenario {i}") for i, x in enumerate(cfg["regla_T2"]["escenarios_si_no_alcanza"], start=1)]
    n0 = len(cfg["regla_T2"]["escenarios_si_no_alcanza"])
    lista += [dict(x, etq=f"Escenario {n0 + i} (informativo)") for i, x in enumerate(cfg["regla_T2"].get("escenarios_anteriores_informativos", []), start=1)]
    csv_ocr = _rutas(cfg)[1] / "ocr_fragmentos_para_revision.csv"
    tam, cls = [], []
    for e in lista:
        T1x, T2x = e["T1"], e["T2"]
        r, ok = contar_test_periodo(cand, docs_tel, T2x, True, "completa", solo_normativo=True, devolver_ok=True)
        pool = aplicar_revision_visual(ok, csv_ocr)
        el, retenidos = separar_ocr_pendiente(pool)
        n_docs = int(el.doc_id.nunique())
        n_a = min(objetivo, capacidad(el, tope_fijo)) if len(el) else 0
        clasif = clasificar_por_documentos(n_docs, objetivo, piso, min_docs_pleno, min_docs_limite)
        en_val = np.array([periodo_de_rango(lo, hi, T1x, T2x) == "val" for lo, hi in zip(elegibles_val.lo_a, elegibles_val.hi_a)], dtype=bool)
        val = elegibles_val[en_val]
        tam.append({"escenario": e["etq"], "T1": str(T1x), "T2": str(T2x), "documentos": n_docs, "fragmentos del pool (dedup)": int(len(pool)),
                    "retenidos por OCR sin revisar": int(len(retenidos)),
                    "gold con tope fijo si se revisara todo el OCR (cota)": min(objetivo, capacidad(pool, tope_fijo)) if len(pool) else 0,
                    f"gold con tope fijo de {tope_fijo}": n_a, "clasificación (diversidad de documentos)": clasif["clasificacion"],
                    "viable para el gold principal": "sí" if clasif["viable"] else "no",
                    "declarar como limitación": "sí" if clasif["declarar_limitacion"] else "no",
                    "regla (tope fijo)": estado_regla(n_a, objetivo, piso),
                    "docs en val": int(len(val)), "de ellos, actos normativos": int(val.acto_normativo.sum())})
        por_doc_clase = el.groupby(["doc_id", "heur_modal"]).size().unstack(fill_value=0) if len(el) else pd.DataFrame()
        muestra = seleccionar(el, n_a, tope_fijo, m["cuotas_heur_modal"], m["sobremuestreo"], m["estratificar_por"], int(cfg["semilla"])) if n_a > 0 else el.iloc[0:0].assign(heur_modal=[])
        cnt = muestra.heur_modal.value_counts()
        # máximo posible de cada clase RESPETANDO el tope fijo (Σ por documento de min(tope, casos de la clase en ese documento)): si es < 20, esa clase no puede salir
        # con 20 casos aunque se cambien las cuotas
        maxc = por_doc_clase.clip(upper=tope_fijo).sum() if tope_fijo > 0 and len(por_doc_clase) else pd.Series(dtype=int)
        fila = {"escenario": e["etq"], "T2": str(T2x), "documentos": n_docs, "clasificación (diversidad de documentos)": clasif["clasificacion"], "N": n_a}
        for c in CLASES:
            fila[c] = f"{int(cnt.get(c, 0))} / {int(maxc.get(c, 0))}" + ("*" if int(cnt.get(c, 0)) < minimo else "")
        fila[f"clases con < {minimo} casos en el gold"] = ", ".join(c for c in CLASES if int(cnt.get(c, 0)) < minimo) if n_a > 0 else "todas"
        fila[f"clases que no pueden llegar a {minimo}"] = ", ".join(c for c in CLASES if int(maxc.get(c, 0)) < minimo) if n_a > 0 else "todas"
        cls.append(fila)
    return pd.DataFrame(tam), pd.DataFrame(cls)


def main():
    cfg = cargar()
    raiz: Path = cfg["_raiz"]
    interim, rep, _ = _rutas(cfg)
    interim.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    if "--solo-reporte" in sys.argv:      # regenera el reporte desde las salidas ya guardadas
        docs = pd.read_parquet(interim / "inventario_docs.parquet")
        frags = pd.read_parquet(interim / "fragmentos.parquet")
        st = json.loads((interim / "dedup_stats.json").read_text(encoding="utf-8"))
        generar_reporte(cfg, docs, frags, frags[frags.candidato].copy(),
                        {k: v for k, v in st.items() if k != "tokenizador"}, st["tokenizador"], rep)
        log("reporte regenerado → reports/fase1_inventario.md")
        return
    T1, T2 = cfg["splits"]["T1"], cfg["splits"]["T2"]
    log(f"Fase 1 · config {cfg['_hash']} · T1={T1} T2={T2} · dedup J>={cfg['dedup']['umbral_jaccard']}")
    contar, lote, tok_desc = cargar_tokenizador(cfg["segmentacion"])
    log(f"tokenizador: {tok_desc}")

    docs, frags = procesar_corpus(cfg, contar, lote)
    normas_ro = cargar_normas_ro(cfg)
    log(f"Registro Oficial: {len(normas_ro)} normas en el manifiesto del Índice Mensual (fecha canónica)")
    docs = preparar_docs(docs, T1, T2, cfg.get("overrides_inventario"), cfg, normas_ro)
    escribir_correcciones_fecha(docs, rep, T1, T2)
    # el dominio de cada fragmento es el de su documento (por emisor/tema), no el de la carpeta de origen
    dom_doc = docs[docs.doc_id.notna()].set_index("doc_id").dominio
    frags["dominio"] = frags.doc_id.map(dom_doc)
    docs = marcar_tabulares(docs, frags, cfg)

    # ---- fragmentos: tokens reales, metadatos del documento, dedup
    log(f"fragmentos: {len(frags):,} (candidatos {int(frags.candidato.sum()):,}); contando tokens…")
    frags["n_tokens"] = lote(frags.texto.tolist())
    info = docs[docs.doc_id.notna()].set_index("doc_id")[[
        "fecha_efectiva", "tipo_documento", "jerarquia", "periodo", "subtipo_scraping", "origen", "clase_acto",
        "forma_acto", "alcance_acto", "acto_normativo", "norma_interna", "es_extracto", "pool_gold", "pool_gold_con_internas",
        "emisor", "confidencial", "lo_c", "hi_c", "lo_a", "hi_a", "nivel_fecha"]]
    frags = frags.join(info, on="doc_id").rename(columns={"fecha_efectiva": "fecha"})
    cand_idx = frags.index[frags.candidato]
    d = cfg["dedup"]
    t1 = time.time()
    grupo, st_dd = agrupar(frags.loc[cand_idx, "texto"].tolist(), d["shingle_palabras"], d["umbral_jaccard"],
                           d["num_perm"], d["bandas"], d["max_bucket"], cfg["semilla"])
    log(f"dedup: {st_dd} · {time.time() - t1:.0f}s")
    frags["grupo"] = -1
    frags.loc[cand_idx, "grupo"] = grupo
    cand = frags[frags.candidato].copy()

    # ---- split del dominio general (por función y por documento) y marcas de exclusión por duplicación
    docs = asignar_splits(docs, cand, cfg)
    docs = congelar_splits(docs, rep)
    frags["split"] = frags.doc_id.map(docs.dropna(subset=["doc_id"]).set_index("doc_id").split)
    grupos_test = set(frags[(frags.dominio == "telecom") & (frags.split == "test") & frags.candidato].grupo) - {-1}
    grupos_tel = set(frags[(frags.dominio == "telecom") & frags.candidato].grupo) - {-1}
    es_gen = frags.dominio == "general"
    frags["excluir_aux_train"] = es_gen & (frags.split == "aux_train") & frags.grupo.isin(grupos_test)
    frags["excluir_gold_ood"] = es_gen & (frags.split == "gold_ood") & frags.grupo.isin(grupos_tel)
    cand = frags[frags.candidato].copy()

    # ---- salvaguarda: el texto de los candidatos del periodo de test va a un archivo aparte
    es_test = (frags.dominio == "telecom") & (frags.split == "test")
    autorizar_test("candidatos_test_periodo", "fase1_inventario")
    frags[es_test].to_parquet(interim / "candidatos_test_periodo.parquet")
    # lista de fragmentos OCR del periodo de test para la revisión visual de la autora (contra el PDF original)
    nombres = docs.dropna(subset=["doc_id"]).set_index("doc_id").nombre
    conf_ids = ids_confidenciales(docs)
    pd.DataFrame({"doc_id": sorted(conf_ids), "nombre": [nombres.get(i) for i in sorted(conf_ids)]}).to_csv(
        interim / "documentos_confidenciales.csv", index=False, encoding="utf-8-sig")      # lo leen el muestreo y las propuestas del manual para no citarlos
    rev = solo_citables(frags[es_test & (frags.texto_origen == "ocr") & frags.candidato], conf_ids).copy()
    exigir_citables(rev, conf_ids, donde="ocr_fragmentos_para_revision.csv")
    rev["archivo"] = rev.doc_id.map(nombres)
    rev["revision_visual_ok"] = ""       # la autora escribe SI cuando compara el fragmento con el PDF
    rev[["frag_id", "archivo", "pagina", "seccion", "acto_normativo", "ocr_conf_pagina", "texto", "revision_visual_ok"]].to_csv(
        rep / "ocr_fragmentos_para_revision.csv", index=False, encoding="utf-8-sig")
    pub = frags.copy()
    pub.loc[es_test, "texto"] = None
    pub.to_parquet(interim / "fragmentos.parquet")
    docs.to_csv(interim / "inventario_docs.csv", index=False, encoding="utf-8-sig")
    docs.to_parquet(interim / "inventario_docs.parquet")
    (interim / "dedup_stats.json").write_text(json.dumps({**st_dd, "tokenizador": tok_desc}, ensure_ascii=False), encoding="utf-8")

    pool = escribir_pool_gold(cfg, docs, cand, interim)
    _t2_estado = "APROBADO" if pool.get("T1_T2_aprobados") else "hipótesis, sin aprobar"
    log(f"pool del gold de telecom (T2 = {pool['T2']}, {_t2_estado}): {pool['fragmentos']} fragmentos de {pool['documentos']} documentos → data/interim/pool_gold_telecom.parquet")
    generar_reporte(cfg, docs, pub, cand, st_dd, tok_desc, rep)
    manifiesto = {"fecha": dt.datetime.now().isoformat(timespec="seconds"), "config_hash": cfg["_hash"],
                  "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                  "tokenizador": tok_desc, "salidas": {}}
    for f in ("inventario_docs.csv", "fragmentos.parquet", "candidatos_test_periodo.parquet", "pool_gold_telecom.parquet"):
        manifiesto["salidas"][f] = hashlib.sha256((interim / f).read_bytes()).hexdigest()
    (interim / "MANIFEST_fase1.json").write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False), encoding="utf-8")
    log("listo → reports/fase1_inventario.md")


def escribir_pool_gold(cfg, docs, cand, interim: Path) -> dict:
    """Pool del gold de telecom = fila 5 del embudo (fragmentos de actos normativos con fecha ≥ T2 que sobreviven a la deduplicación contra todo el
    material anterior). Es la ENTRADA del muestreo del test gold (src/sampling/muestreo_test.py): la deduplicación necesita el corpus completo, por eso se
    calcula aquí y se guarda. Depende de la HIPÓTESIS de T2 (no fijada): el archivo hermano .json lo declara y el muestreo lo hereda."""
    T1, T2 = cfg["splits"]["T1"], cfg["splits"]["T2"]
    tel_docs = docs[docs.procesado & docs.doc_id.notna() & docs.excluido_motivo.isna() & (docs.dominio == "telecom")]
    autorizar_test("pool_gold_telecom", "fase1_inventario")
    res, ok = contar_test_periodo(cand, tel_docs, T2, True, "completa", solo_normativo=True, devolver_ok=True)
    ok = ok.drop(columns=[c for c in ("excluir_aux_train", "excluir_gold_ood") if c in ok])
    ok.to_parquet(interim / "pool_gold_telecom.parquet")
    meta = {"T1": str(T1), "T2": str(T2), "T1_T2_aprobados": bool(cfg["splits"].get("aprobados", False)), "config_hash": cfg["_hash"],
            "fragmentos": int(len(ok)), "documentos": int(ok.doc_id.nunique()), "dedup": res,
            "sha256": hashlib.sha256((interim / "pool_gold_telecom.parquet").read_bytes()).hexdigest()}
    (interim / "pool_gold_telecom.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


# ------------------------------------------------------------------ reporte
def _clase_fecha(r) -> str:
    if pd.notna(r.fecha_ro) and r.fecha_ro_confianza == "alta":
        return "1 · fecha RO en membrete o encabezado Lexis (alta)"
    if pd.notna(r.fecha_expedicion):
        return "2 · sin RO en membrete; fecha de expedición/firma" + (" (RO solo citado)" if pd.notna(r.fecha_ro) else "")
    if pd.notna(r.fecha_nombre_archivo):
        return "3 · sin RO ni expedición; solo fecha completa en el nombre del archivo"
    if r.fecha_efectiva_fuente == "sitio_arcotel":
        return "3b · sin fecha legible en el texto; solo la fecha de subida al sitio de ARCOTEL"
    if pd.notna(r.fecha_ro):
        return "4 · sin fecha efectiva (el RO hallado es una cita, no se usa)"
    return "5 · sin ninguna fecha (con texto)" if r.estado_texto in ("con_texto", "parcial") else "6 · sin ninguna fecha (sin texto: pendiente de OCR)"


def resumen_scraping(cfg: dict) -> tuple[pd.DataFrame, dict] | None:
    base = _base_fuente(cfg, cfg["fuentes"]["telecom_arcotel_web"])
    man = base / "manifiesto.jsonl"
    if not man.exists():
        return None
    df = pd.DataFrame([json.loads(ln) for ln in man.read_text(encoding="utf-8").splitlines() if ln.strip()])
    df = df.drop_duplicates(subset="url", keep="last")
    tabla = df.groupby(["clase", "subtipo", "anio", "estado"], dropna=False).size().reset_index(name="PDF")
    reg = cfg["_raiz"] / "reports" / "scraping_arcotel.jsonl"
    ev = collections.Counter()
    peticiones = 0
    if reg.exists():
        for ln in reg.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                e = json.loads(ln)
                ev[e["evento"]] += 1
                peticiones += e.get("peticiones", 0) if e["evento"] == "fin" else 0
    clasif = base / "listado" / "clasificacion.json"
    return tabla, {"eventos": dict(ev), "peticiones": peticiones,
                   "clasificacion": json.loads(clasif.read_text(encoding="utf-8")) if clasif.exists() else None}


def escribir_descartados(docs: pd.DataFrame, rep: Path) -> pd.DataFrame:
    """descartados.csv: (1) archivos que no son PDF y (2) PDF que no entran al corpus (régimen anterior a la LOT o no son acto normativo).
    Nada se borra ni se ignora en silencio: cada fila lleva su motivo."""
    filas = []
    for r in docs[docs.procesado == False].itertuples():  # noqa: E712
        obs, alerta = describir(Path(r.ruta_absoluta))
        filas.append({"nombre": r.nombre, "ruta": r.ruta_absoluta, "extension": r.ext, "tamano_bytes": int(r.tam_bytes),
                      "carpeta_origen": r.subcarpeta or "(raíz)", "dominio": r.dominio, "motivo_exclusion": "formato_no_pdf",
                      "observacion": obs, "alerta": alerta})
    if "excluido_motivo" in docs:
        for r in docs[docs.procesado & docs.doc_id.notna() & docs.excluido_motivo.notna()].itertuples():
            filas.append({"nombre": r.nombre, "ruta": r.ruta_absoluta, "extension": r.ext, "tamano_bytes": int(r.tam_bytes),
                          "carpeta_origen": r.subcarpeta or f"({r.origen})", "dominio": r.dominio,
                          "motivo_exclusion": str(r.excluido_motivo).split(" (")[0], "observacion": r.excluido_motivo, "alerta": ""})
    df = pd.DataFrame(filas).sort_values(["motivo_exclusion", "extension", "carpeta_origen", "nombre"])
    df.to_csv(rep / "descartados.csv", index=False, encoding="utf-8-sig")
    return df


def escribir_cambios(docs: pd.DataFrame, rep: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """cambios_de_dominio.csv (dominio por emisor/tema vs carpeta de origen) y documentos_tabulares.csv (los que fueron a aux_train)."""
    con = docs[docs.doc_id.notna() & docs.procesado]
    cam = con[con.dominio != con.dominio_origen][["nombre", "origen", "dominio_origen", "dominio", "emisor", "emisor_detalle", "tipo_documento", "jerarquia", "lo_a", "n_candidatos"]]
    cam.sort_values(["dominio_origen", "dominio", "nombre"]).to_csv(rep / "cambios_de_dominio.csv", index=False, encoding="utf-8-sig")
    tab = con[con.es_tabular | con.es_anexo | con.destino_forzado.notna()][["nombre", "dominio", "emisor", "frac_tabular", "es_tabular", "es_anexo", "destino_forzado", "lo_a", "n_candidatos", "split_nota"]]
    tab.sort_values(["dominio", "nombre"]).to_csv(rep / "documentos_tabulares.csv", index=False, encoding="utf-8-sig")
    return cam, tab


def tabla_llm(cfg: dict, cand: pd.DataFrame, docs_tel: pd.DataFrame, T2) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Tabla de LLM propuestos (fuentes primarias) con el subconjunto anti-contaminación de cada uno y el común."""
    ac = cfg["anti_contaminacion"]
    margen = pd.DateOffset(months=ac["margen_meses"])
    filas, desdes = [], []
    for m in ac["propuestos_llm"]:
        base = pd.Timestamp(m["cutoff"]) if m.get("cutoff") else pd.Timestamp(m["lanzamiento"])
        desde = base + margen
        desdes.append(desde)
        r = contar_test_periodo(cand, docs_tel, T2, True, "completa", desde=desde, solo_normativo=True)
        filas.append({"modelo": m["nombre"], "versión exacta": m["version_exacta"],
                      "cutoff declarado": m["cutoff_texto"], "URL de la fuente": m["fuente_cutoff"],
                      "lanzamiento (respaldo)": m.get("lanzamiento_texto", ""), "tipo": "declarado" if m.get("cutoff") else "ESTIMADO (lanzamiento)",
                      "fecha base": f"{base:%Y-%m-%d}", "+3 meses = desde": f"{desde:%Y-%m-%d}",
                      "fragmentos normativos posteriores": r["frag_restantes"], "uso": m["uso"]})
    tardia = max(desdes)
    comun = contar_test_periodo(cand, docs_tel, T2, True, "completa", desde=tardia, solo_normativo=True)
    sens = []
    for s in ac["sensibilidad_modelo_mas_reciente"]:
        desde = pd.Timestamp(s["cutoff"]) + margen
        r = contar_test_periodo(cand, docs_tel, T2, True, "completa", desde=desde, solo_normativo=True)
        sens.append({"si el modelo más reciente fuera": s["nombre"], "cutoff": s["cutoff_texto"], "fuente": s["fuente_cutoff"],
                     "+3 meses = desde": f"{desde:%Y-%m-%d}", "fragmentos normativos posteriores": r["frag_restantes"]})
    return pd.DataFrame(filas), pd.DataFrame(sens), comun["frag_restantes"]


def cargar_normas_ro(cfg: dict) -> list[dict]:
    ruta = cfg["_raiz"] / cfg["scraping"]["registro_oficial"]["salida"] / "manifiesto_normas.jsonl"
    if not ruta.exists():
        return []
    return [json.loads(ln) for ln in ruta.read_text(encoding="utf-8").splitlines() if ln.strip()]


def escribir_correcciones_fecha(docs: pd.DataFrame, rep: Path, T1, T2) -> pd.DataFrame:
    """Documentos que ya teníamos y cuya fecha se corrige (o se completa) con la fecha de publicación oficial del Registro Oficial."""
    m = docs[docs.en_indice_ro & docs.doc_id.notna()].copy()
    m["dias_de_diferencia"] = (m.ro_fecha_publicacion - m.fecha_previa_a_ro).dt.days
    m["periodo_antes"] = [periodo_de_rango(f, f, T1, T2) if pd.notna(f) else "sin_fecha" for f in m.fecha_previa_a_ro]
    m["periodo_despues"] = [periodo_de_rango(f, f, T1, T2) for f in m.ro_fecha_publicacion]
    m["cambia_de_periodo"] = m.periodo_antes != m.periodo_despues
    cols = ["nombre", "dominio", "ro_tipo_edicion", "ro_numero_edicion", "fecha_previa_a_ro", "fuente_previa_a_ro", "ro_fecha_publicacion",
            "dias_de_diferencia", "periodo_antes", "periodo_despues", "cambia_de_periodo"]
    m[cols].sort_values("dias_de_diferencia", key=lambda s: s.abs().fillna(9999), ascending=False).to_csv(
        rep / "correcciones_fecha_ro.csv", index=False, encoding="utf-8-sig")
    return m


def seccion_registro_oficial(cfg, docs, normas: list[dict], T1, T2) -> list[str]:
    """Universo publicado en el Registro Oficial por ARCOTEL, MINTEL y SCE (Índice Mensual), su cobertura en el corpus y las fechas corregidas."""
    L: list[str] = []
    A = L.append
    A("## Registro Oficial (Paso 3, aprobado): Índice Mensual, universo publicado y fecha canónica\n")
    if not normas:
        A("El manifiesto de normas aún no existe (`python -m src.scraping.registro_oficial listar`, `indices`, `normas`).\n")
        return L
    sc = cfg["scraping"]["registro_oficial"]
    A("El sitio publica **ediciones completas** (un PDF por edición; una norma suelta no se puede bajar) y tú pediste no descargarlas: **no se descargó ninguna**. "
      "Se leyeron los **Índices Mensuales** de legislación (un PDF por mes; no son una edición): listan cada norma por institución emisora con su edición y su fecha "
      "oficial de publicación. Cumple robots.txt de ambos hosts (regla del RFC 9309), ≥ 2 s entre peticiones, User-Agent identificable, reanudable, con manifiesto "
      "(`data/raw/registro_oficial/manifiesto_indices.jsonl` y `manifiesto_normas.jsonl`) y sin bloqueos. "
      f"Ventana: desde {sc['desde']}. Emisores: {', '.join(sc['emisores'])}; otros emisores solo si el título coincide con palabras clave del sector.\n")
    n = pd.DataFrame(normas)
    n["anio"] = n.fecha_publicacion.str[:4]
    con_doc = entradas_con_documento(docs[docs.doc_id.notna()], normas)
    n["en_corpus"] = [i in con_doc for i in range(len(n))]
    obj = n[n.emisor.isin(["ARCOTEL", "MINTEL", "SCE"])]
    A("### Universo publicado por año (emisores ARCOTEL, MINTEL y SCE)\n")
    A("`naturaleza` se estima por el primer verbo del resumen del RO (expide, reforma, deroga, establece, aprueba → general; delega, designa, otorga, declara → individual). "
      "No clasifica documentos, y desde 2022 el formato de los resúmenes cambió y muchas quedan indeterminadas.\n")
    g = obj.groupby(["emisor", "anio", "naturaleza"]).size().unstack("naturaleza", fill_value=0).reset_index()
    for c in ("general", "indeterminada", "individual"):
        if c not in g:
            g[c] = 0
    g["total"] = g.general + g.indeterminada + g.individual
    A(md(g[["emisor", "anio", "general", "indeterminada", "individual", "total"]].sort_values(["emisor", "anio"])))
    A("### Cobertura: normas generales o indeterminadas publicadas vs. documentos con texto ya en el corpus\n")
    nn = obj[obj.naturaleza != "individual"]
    c = nn.groupby(["emisor", "anio"]).agg(publicadas=("titulo", "count"), con_texto_en_corpus=("en_corpus", "sum")).reset_index()
    c["con_texto_en_corpus"] = c.con_texto_en_corpus.astype(int)
    c["sin_texto"] = c.publicadas - c.con_texto_en_corpus
    A(md(c.sort_values(["emisor", "anio"])))
    falta = nn[(~nn.en_corpus) & (nn.anio >= "2025")].sort_values("fecha_publicacion")
    A(f"Publicadas en 2025–2026 (generales o indeterminadas) **sin texto** en el corpus: **{len(falta)}**. Son el objetivo natural para completar el pool; el texto "
      "no se puede sacar del RO sin bajar la edición completa (decisión pendiente, en el resumen).\n")
    if len(falta):
        A(md(falta.assign(titulo=falta.titulo.str.slice(0, 95), numero=falta.numero_norma.str.slice(0, 24), ed=falta.numero_edicion.astype("Int64"))[
            ["fecha_publicacion", "emisor", "numero", "ed", "naturaleza", "titulo"]].head(45)))
    ed = nn.drop_duplicates(subset=["tipo_edicion", "numero_edicion", "fecha_publicacion"])
    A(f"Ediciones distintas del RO que contienen al menos una norma general o indeterminada de estos tres emisores: **{len(ed)}**. Bajar solo esas sería una excepción "
      "a tu regla de no bajar ediciones completas: no se hace sin tu aprobación.\n")
    A("### Fecha canónica: documentos del corpus emparejados con el Índice\n")
    m = docs[docs.en_indice_ro & docs.doc_id.notna()].copy()
    m["dias"] = (m.ro_fecha_publicacion - m.fecha_previa_a_ro).dt.days
    dif = m[m.dias.fillna(1) != 0]
    cambia = [(periodo_de_rango(f, f, T1, T2) != periodo_de_rango(p, p, T1, T2)) if pd.notna(p) else True
              for f, p in zip(dif.ro_fecha_publicacion, dif.fecha_previa_a_ro)]
    A(f"Documentos emparejados por número de norma (solo el número propio de la entrada del Índice; los títulos citan otras normas): **{len(m)}** (telecom: {int((m.dominio == 'telecom').sum())}). "
      f"Su fecha difería o faltaba en **{len(dif)}**, y en **{int(sum(cambia))}** cambia el periodo (train/val/test) con las hipótesis T1/T2. Lista completa: `reports/correcciones_fecha_ro.csv`.\n")
    conf = docs[docs.doc_id.notna() & docs.ro_conflicto.notna()] if "ro_conflicto" in docs else docs.iloc[0:0]
    A(f"Emparejamientos **rechazados** por incoherencia (el RO publica antes de que el documento se firme o más de 400 días después; suele ser numeración repetida del Directorio): "
      f"**{len(conf)}**; conservan su fecha original y quedan para revisión en `reports/ro_conflictos_fecha.csv`.\n")
    if len(conf):
        conf[["nombre", "dominio", "fecha_efectiva", "fecha_efectiva_fuente", "ro_conflicto"]].to_csv(_rutas(cfg)[1] / "ro_conflictos_fecha.csv", index=False, encoding="utf-8-sig")
    if len(dif):
        A(md(dif.assign(archivo=dif.nombre.str.slice(0, 50), antes=dif.fecha_previa_a_ro.dt.strftime("%Y-%m-%d"), fuente_antes=dif.fuente_previa_a_ro,
                        ro=dif.ro_fecha_publicacion.dt.strftime("%Y-%m-%d"), edicion=dif.ro_numero_edicion.astype("Int64"))[
            ["archivo", "antes", "fuente_antes", "ro", "edicion", "dias"]].sort_values("dias", key=lambda s: s.abs(), ascending=False).head(25)))
    pn = docs[docs.doc_id.notna() & docs.pool_gold & docs.dominio.isin(["telecom", "competencia"])] if "pool_gold" in docs else docs.iloc[0:0]
    if len(pn):
        A("Actos del pool del gold y su presencia en el Índice del RO (una norma de aplicación general debió publicarse en el RO):\n")
        A(md(pn.assign(archivo=pn.nombre.str.slice(0, 55), en_indice=pn.en_indice_ro.map({True: "sí", False: "no"}), fecha=pn.lo_c.dt.strftime("%Y-%m-%d"),
                       fuente_fecha=pn.fecha_efectiva_fuente)[["archivo", "en_indice", "fecha", "fuente_fecha"]]))
    return L


def seccion_decisiones(cfg, docs, frags, cand, T2) -> list[str]:
    """Decisiones del 2026-09-20: dominios, ventana desde la LOT, exclusiones, normas internas, tabulares y actos normativos por año."""
    L: list[str] = []
    A = L.append
    pr = docs[docs.procesado & docs.doc_id.notna()].copy()
    en = pr[pr.excluido_motivo.isna()]
    escribir_cambios(pr, _rutas(cfg)[1])
    A("## Cambios por las decisiones de la autora (2026-09-20)\n")
    A("### 1. Dominios y ventana temporal\n")
    A(f"Ventana del corpus telecom y competencia: desde **{cfg['ventana_corpus']['desde']}** (LOT). Dominio por emisor y tema (no por carpeta). "
      "Documentos únicos procesados por dominio (`en corpus` = no excluidos; los excluidos están en `reports/descartados.csv`):\n")
    fr = cand.groupby("dominio").size().rename("fragmentos candidatos (todos)")
    fc = cand[cand.split != "excluido"].groupby("dominio").size().rename("fragmentos candidatos (en corpus)")
    t = pr.groupby("dominio").agg(docs=("doc_id", "count"), en_corpus=("excluido_motivo", lambda s: int(s.isna().sum()))).join(fr).join(fc).fillna(0).astype(int)
    t["excluidos"] = t.docs - t.en_corpus
    A(md(t.reset_index()[["dominio", "docs", "en_corpus", "excluidos", "fragmentos candidatos (todos)", "fragmentos candidatos (en corpus)"]]))
    cam = pr[pr.dominio != pr.dominio_origen]
    if len(cam):
        A(f"Documentos cuyo dominio cambió respecto de la carpeta de origen: **{len(cam)}** (lista completa en `reports/cambios_de_dominio.csv`).\n")
        ct = cam.groupby(["dominio_origen", "dominio"]).agg(docs=("doc_id", "count"), ejemplos=("nombre", lambda s: "; ".join(x[:38] for x in list(s)[:3]))).reset_index()
        A(md(ct))
    A("Emisor (campo `emisor`; CONATEL, SENATEL, SUPERTEL, Asamblea, GAD y desconocidos → `otro`, con el detalle en `emisor_detalle`):\n")
    A(md(en.groupby(["dominio", "emisor"]).agg(docs=("doc_id", "count")).reset_index()))
    A("Categorías temáticas (dimensión aparte del tipo deóntico; no afectan a los splits): " + ", ".join(f"`{c}`" for c in cfg["categorias_tematicas"]) +
      ". Muestreo del gold: estratificado por " + " y ".join(f"`{c}`" for c in cfg["muestreo"]["estratificar_por"]) + " dentro de cada dominio; "
      "si el tiempo aprieta se recorta primero `gold_ood`, luego el gold de competencia; el de telecom no se toca.\n")

    A("### 2. Normas internas de la agencia (aux_train por decisión de la autora: no cuentan para el umbral ni entran al gold)\n")
    ni = pr[pr.acto_normativo_acto & pr.norma_interna]
    if len(ni):
        A("**Quién las emite:** la propia ARCOTEL (Dirección Ejecutiva). No son normativa interna de un operador ni normas técnicas: son reglas de "
          "organización de la agencia (comités, fondo rotativo, conducta de sus servidores) cuyos destinatarios no son los prestadores. Muestra:\n")
        A(md(ni.assign(archivo=ni.nombre.str.slice(0, 45), titulo=ni.objeto_operativo.fillna("").str.slice(0, 95), emisor_detalle=ni.emisor_detalle,
                       autoridad=ni.autoridad_emisora, fecha=ni.lo_a.dt.strftime("%Y-%m-%d"), extracto=ni.es_extracto.map({True: "sí", False: ""}),
                       fragmentos=ni.n_candidatos.fillna(0).astype(int)).sort_values("fragmentos", ascending=False)[
            ["archivo", "titulo", "emisor_detalle", "autoridad", "fecha", "extracto", "fragmentos"]]))
    else:
        A("No hay normas internas detectadas.\n")

    A("### 3. Documentos tabulares y anexos → aux_train (nunca al gold)\n")
    tb = pr[pr.es_tabular | pr.es_anexo | pr.destino_forzado.notna()]
    A(f"Regla: un documento es predominantemente tabular si al menos el {cfg['tabular']['fraccion_fragmentos_min']:.0%} de sus candidatos son «de tabla» "
      f"(≥ {cfg['tabular']['razon_digitos_min']:.0%} de dígitos o ≥ {cfg['tabular']['numeros_por_palabra_min']:.0%} de tokens numéricos) y tiene al menos "
      f"{cfg['tabular']['min_fragmentos']} candidatos (hipótesis, parametrizable). Se aplicó a todo el pool. Movidos (**{len(tb)}**; lista en `reports/documentos_tabulares.csv`):\n")
    if len(tb):
        A(md(tb.assign(archivo=tb.nombre.str.slice(0, 55), fecha=tb.lo_a.dt.strftime("%Y-%m-%d"), frac_tabular=tb.frac_tabular.round(2),
                       motivo=np.where(tb.destino_forzado.notna(), "forzado (decisión de la autora)", np.where(tb.es_tabular, "tabular", "anexo/formulario")),
                       fragmentos=tb.n_candidatos.fillna(0).astype(int))[["dominio", "archivo", "fecha", "frac_tabular", "motivo", "fragmentos"]].head(40)))
    ocr_rev = frags[(frags.dominio == "telecom") & (frags.split == "test") & frags.candidato & (frags.texto_origen == "ocr")]
    A(f"Revisiones OCR canceladas por el Plan Nacional de Frecuencias: 79. Fragmentos OCR que quedan en el pool del gold y que sí revisas tú: **{len(ocr_rev)}** "
      "(`reports/ocr_fragmentos_para_revision.csv`).\n")

    A("### 4. Actos normativos por año (dominios telecom y competencia)\n")
    pn = en[en.acto_normativo_acto & en.dominio.isin(["telecom", "competencia"])].copy()
    pn["año"] = np.where(pn.nivel_fecha == "completa", pn.lo_c.dt.year.astype("Int64").astype(str),
                         np.where(pn.nivel_fecha == "anio", pn.hi_a.dt.year.astype("Int64").astype(str) + " (solo año)", "sin fecha"))
    if len(pn):
        g = pn.groupby(["dominio", "año"]).agg(docs=("doc_id", "count"), fragmentos=("n_candidatos", lambda s: int(s.fillna(0).sum())),
                                                 en_pool=("pool_gold", "sum"), internas=("norma_interna", "sum"),
                                                 tabulares=("es_tabular", "sum")).reset_index()
        for c in ("en_pool", "internas", "tabulares"):
            g[c] = g[c].astype(int)
        for f in FORMAS_NORMATIVAS:
            g[f.replace("_", " ")] = g.apply(lambda r, f=f: int(((pn.dominio == r.dominio) & (pn["año"] == r["año"]) & (pn.forma_acto == f)).sum()), axis=1)
        A(md(g.sort_values(["dominio", "año"])))
        A("_Solo documentos con texto ya en el corpus; el universo publicado por año (ARCOTEL, MINTEL, SCE) está en la sección del Registro Oficial._\n")
    return L


def generar_reporte(cfg, docs, frags, cand, st_dd, tok_desc, rep: Path):
    T1, T2 = cfg["splits"]["T1"], cfg["splits"]["T2"]
    proc_todo = docs[docs.procesado & docs.doc_id.notna()].copy()      # documentos únicos procesados (incluye los excluidos del corpus)
    proc = proc_todo[proc_todo.excluido_motivo.isna()].copy()          # los que entran al corpus
    tel_todo = proc_todo[proc_todo.dominio == "telecom"]
    tel_docs = proc[proc.dominio == "telecom"]
    gen_docs = proc[proc.dominio == "general"]
    minimo = cfg["regla_T2"]["minimo_fragmentos_test"]
    L: list[str] = []
    A = L.append

    _t1_t2_estado = "APROBADOS" if cfg["splits"].get("aprobados") else "hipótesis, sin aprobar"
    A("# Fase 1 — Inventario, segmentación, OCR y casi-duplicados\n")
    A(f"Corrida {dt.datetime.now():%Y-%m-%d %H:%M} · config `{cfg['_hash']}` · **T1 = {T1}**, **T2 = {T2}** "
      f"({_t1_t2_estado}) · dedup: shingles de {cfg['dedup']['shingle_palabras']} palabras, Jaccard ≥ {cfg['dedup']['umbral_jaccard']} · "
      f"tokenizador: {tok_desc}.\n")
    A("Alcance: el corpus es exclusivamente PDF. Tres dominios: **`telecom`** (ARCOTEL, MINTEL, LOT y reglamentos del sector) es el corpus "
      "principal, fija T1/T2 y aporta el test gold; **`competencia`** (SCE: resoluciones, instructivos, normativa de mercados relevantes "
      "y poder de mercado) entra al entrenamiento y tiene gold propio (~100 fragmentos), reportado aparte para medir transferencia entre "
      "reguladores; **`general`** (Superintendencia de Compañías, SRI, códigos y leyes generales) es entrenamiento auxiliar (aux_train) y "
      "gold fuera de dominio (gold_ood), **sin corte temporal**, con separación por documento completo. **Ningún resultado agrega "
      "dominios: toda tabla lleva la columna `dominio`.** El dominio se asigna por emisor y tema, no por carpeta. `contratos` sigue fuera "
      "de alcance: pendiente de decisión y de despeje de confidencialidad.\n")
    A("> **Advertencia sobre `gold_ood`.** " + " ".join(str(cfg["dominios"]["general"]["advertencia_contaminacion"]).split()) + "\n")
    A("**Definición de candidato (autora):** fragmento de un acto normativo (ley, reglamento, resolución, acuerdo ministerial, "
      "norma técnica), con fecha de publicación posterior a T2, que sobrevive a la deduplicación contra todo el material "
      "anterior a T2. Una **resolución** solo cuenta como acto normativo si su parte dispositiva es de alcance **general** "
      "(se decide por la cláusula operativa que sigue a RESUELVE/EXPIDE y por su objeto, no por quién firma; reglas y auditoría en B). "
      "El documento debe traer el texto de la norma: los **extractos** (resumen de la parte resolutiva) y los **anexos técnicos** "
      "(cuadros) no aportan candidatos. La fecha usada es la de expedición/firma o RO leída del documento (fecha completa), no una "
      "fecha de subida, salvo último recurso.\n")

    L += seccion_decisiones(cfg, docs, frags, cand, T2)
    L += seccion_registro_oficial(cfg, docs, cargar_normas_ro(cfg), T1, T2)

    # ------- A. Embudo
    tabla_e, ex, nn = embudo(cand, tel_docs, T2)
    r5, r6 = ex["r5"], ex["r6"]
    A("## Resumen para el Punto de Control\n")
    A(f"### A. Embudo del periodo de test (telecom, fecha completa ≥ {T2})\n")
    A(md(tabla_e))
    A(f"Deduplicación de la fila 5 ({r5['frag_candidatos_antes_dedup']} antes): − {r5['casi_dup_de_texto_previo_a_T2']} casi-duplicados de "
      f"documentos telecom anteriores a T2; − {r5['casi_dup_de_texto_general']} del dominio general; − {r5['casi_dup_de_texto_sin_fecha']} de "
      f"documentos telecom sin fecha; − {r5['dup_internos_del_periodo']} repetidos dentro del propio periodo = **{r5['frag_restantes']}**. "
      f"Las cifras del informe anterior (4 219 y 731) usaban otras definiciones: el 4 219 eran fragmentos de documentos tipo norma del "
      f"periodo tras deduplicar solo contra telecom anterior a T2, sin filtrar por alcance; el 731 ya era del periodo de test (posterior a T2) "
      f"pero clasificaba por la autoridad que firma, no por el alcance del acto: no son comparables con este embudo.\n")

    # ------- B. No normativos
    A("### B. Qué son los fragmentos que no son actos normativos (periodo de test, antes de deduplicar)\n")
    g = nn.groupby("motivo").agg(fragmentos=("frag_id", "count"), documentos=("doc_id", "nunique")).reset_index().sort_values("fragmentos", ascending=False)
    A(md(g))
    per = tel_docs[tel_docs.lo_c >= pd.Timestamp(T2)]
    A("_No son, en su mayoría, anexos, formularios ni exposiciones de motivos: son **resoluciones completas** (con considerandos y "
      "parte dispositiva, con lenguaje deóntico) pero decididas para un caso —recursos de apelación y de revisión, nulidades, "
      "prescripciones, trámites de un proceso de adjudicación— o para la propia agencia —presupuesto, POA, plan anual de contratación, "
      "actas, comisiones de servicio—. Solo el anexo del Plan Nacional de Frecuencias es un anexo propiamente dicho (cuadros). Las "
      "exposiciones de motivos (considerandos) **no** son documentos aparte: van dentro de cada acto y se ven en la diferencia entre las "
      "filas 3 y 4 del embudo (etiqueta `seccion`)._\n")
    A("**Auditoría de la clasificación por alcance.** Evidencia, en orden: (1) la cláusula que sigue a RESUELVE/EXPIDE (\"Expedir el acto "
      "normativo…\", forma nominal \"La actualización de la regulación…\" o \"Artículo N.- <VERBO>…\", con N en cifras o letras); (2) título "
      "Objeto/Ámbito en el primer artículo; (3) primer verbo reconocido de los seis primeros artículos. Verbos → alcance:\n")
    A(md(pd.DataFrame(REGLAS_VERBO, columns=["verbos", "alcance", "criterio"])))
    ct = per[per.origen == "scraping_arcotel"].assign(regla=lambda d: d.regla_alcance.fillna("(sin cláusula legible)")).groupby(
        ["alcance_acto", "regla"]).agg(documentos=("doc_id", "count"), fragmentos=("n_candidatos", "sum")).reset_index()
    ct["fragmentos"] = ct.fragmentos.astype(int)
    A("Regla que decidió cada documento del periodo (resoluciones descargadas de ARCOTEL):\n")
    A(md(ct))
    gen = per[(per.alcance_acto == "general") | per.acto_normativo].sort_values("n_candidatos", ascending=False)
    gg = gen.assign(archivo=gen.nombre.str.slice(0, 60), extracto=gen.es_extracto.map({True: "sí", False: ""}),
                    interna=gen.norma_interna.map({True: "sí", False: ""}), normativo=gen.acto_normativo.map({True: "sí", False: "no"}),
                    fragmentos=gen.n_candidatos.fillna(0).astype(int))[[
        "archivo", "forma_acto", "regla_alcance", "extracto", "interna", "normativo", "texto_origen", "fragmentos"]]
    A("**Todos** los documentos del periodo de alcance general (para que los verifiques uno a uno):\n")
    A(md(gg))
    ov = docs[docs.get("override_nota").notna()] if "override_nota" in docs else docs.iloc[0:0]
    if len(ov):
        A("Correcciones manuales (config `overrides_inventario`):\n")
        A(md(ov[["nombre", "tipo_documento", "forma_acto", "override_nota"]].assign(nombre=ov.nombre.str.slice(0, 50))))

    # ------- C. OCR
    A("### C. OCR\n")
    nat = tel_todo[tel_todo.requiere_ocr.fillna(False)]
    en_test = nat[nat.lo_a >= pd.Timestamp(T2)]
    leidos = nat[nat.ocr_estado.isin(["aplicado", "baja_confianza", "no_requerido"]) & (nat.lo_a >= pd.Timestamp("2025-01-01"))]
    A(f"Criterio corregido: una página está escaneada si tiene menos de {cfg['extraccion']['min_letras_pagina']} letras nativas **y** una "
      f"imagen que cubre al menos el {cfg['extraccion']['cobertura_imagen_escaneo']:.0%} de la página (una nota corta con texto nativo no lo está). "
      f"Con él, **{len(nat)}** de {len(tel_todo)} PDF de telecom tienen alguna página escaneada ({int((nat.estado_texto == 'sin_texto').sum())} sin "
      f"texto nativo en casi ninguna página, {int((nat.estado_texto == 'parcial').sum())} parciales, {int((nat.estado_texto == 'con_texto').sum())} con texto salvo alguna página); general: "
      f"{int(gen_docs.requiere_ocr.fillna(False).sum())}. **{len(en_test)}** caen en el periodo de test (≥ T2) y **{len(leidos)}** en total desde 2025-01-01 "
      f"(se leyeron también los de 2025 para que los escenarios alternativos de T2 no tengan un punto ciego). Se ejecutó Tesseract "
      f"{'5.5.3'} (`--oem 1 -l spa --psm {cfg['ocr']['psm']}`, {cfg['ocr']['dpi']} dpi, `spa.traineddata` de tessdata_best) solo sobre esos PDF.\n")
    desc = leidos["ocr_paginas_descartadas"] if "ocr_paginas_descartadas" in leidos else leidos["paginas_ocr"] * 0
    # en los documentos bajo el umbral el OCR no se usa (paginas_ocr = 0): se muestra cuántas páginas se leyeron y descartaron
    leidos = leidos.assign(paginas_ocr=np.where(leidos.ocr_estado == "baja_confianza", desc, leidos.paginas_ocr))
    oc = leidos.assign(estado_ocr=leidos.ocr_estado, fecha=leidos.lo_a.dt.strftime("%Y-%m-%d"))[[
        "nombre", "fecha", "n_paginas", "paginas_ocr", "ocr_conf_media", "ocr_conf_min_pagina", "ocr_criticas_modal", "ocr_criticas_cifra", "estado_ocr", "texto_origen"]]
    oc = oc.sort_values("ocr_conf_media", na_position="last").copy()
    oc["nombre"] = oc.nombre.str.slice(0, 50)
    A(md(oc.rename(columns={"paginas_ocr": "páginas OCR", "n_paginas": "páginas", "ocr_conf_media": "conf. media doc", "ocr_conf_min_pagina": "conf. mín. página",
                            "ocr_criticas_modal": "modales/negaciones dudosos", "ocr_criticas_cifra": "cifras dudosas"}).fillna("")))
    todos_ocr = nat[nat.ocr_estado.isin(["aplicado", "baja_confianza", "no_requerido"])]
    A(f"OCR en total (fecha o año desde 2015-02-18, más los que no tienen fecha): **{len(todos_ocr)}** PDF de telecom leídos ({int(todos_ocr.paginas_ocr.fillna(0).sum() + todos_ocr.get('ocr_paginas_descartadas', pd.Series(0, index=todos_ocr.index)).fillna(0).sum())} páginas), "
      f"confianza media por documento: mín. {todos_ocr.ocr_conf_media.min():.1f} · mediana {todos_ocr.ocr_conf_media.median():.1f} · máx. {todos_ocr.ocr_conf_media.max():.1f}. "
      f"Estado: {todos_ocr.ocr_estado.value_counts().to_dict()}. Pendientes de OCR (sin leer): **{int((nat.ocr_estado == 'pendiente').sum())}**. La tabla de arriba detalla los de 2025 en adelante; "
      "el resto (histórico, entrenamiento y validación) está en `reports/ocr_resumen.csv`, y sus modales, negaciones y cifras dudosos en `reports/ocr_palabras_criticas.csv`.\n")
    bajos = todos_ocr[todos_ocr.ocr_estado == "baja_confianza"]
    A(f"Umbral de confianza media por documento: **{cfg['ocr']['umbral_confianza_media_doc']}** (hipótesis; palabras con confianza < "
      f"{cfg['ocr']['umbral_confianza_palabra_critica']} se listan en `reports/ocr_palabras_criticas.csv`). Documentos por debajo del umbral: "
      f"**{len(bajos)}**. Se marcan y su OCR NO se usa: si el documento es sobre todo escaneado (más de {cfg['ocr']['frac_paginas_ocr_descarta_documento']:.0%} de "
      f"sus páginas) se descarta entero; si es sobre todo nativo, se conserva su texto nativo y solo se descartan esas páginas.\n")
    if len(bajos):
        A(md(bajos.assign(archivo=bajos.nombre.str.slice(0, 55), fecha=bajos.lo_a.dt.strftime("%Y-%m-%d"), paginas_leidas_por_ocr=bajos.get("ocr_paginas_descartadas"),
                          decision=np.where(bajos.motivo_no_procesado == "ocr_baja_confianza", "documento descartado (no se usa)",
                                            "se usa el texto nativo; páginas OCR descartadas"))[[
            "archivo", "fecha", "n_paginas", "paginas_leidas_por_ocr", "ocr_conf_media", "decision"]]))
    fo = frags[(frags.dominio == "telecom") & (frags.lo_c >= pd.Timestamp(T2)) & frags.candidato & (frags.texto_origen == "ocr")]
    fon = fo[fo.acto_normativo.fillna(False).astype(bool)]
    A(f"Fragmentos con `texto_origen = ocr` en el periodo posterior a T2 (todos los documentos): **{len(fo)}** candidatos en {fo.doc_id.nunique()} "
      f"documentos; solo **{len(fon)}** ({fon.doc_id.nunique()} documentos) son de actos normativos, y de ellos **{r5['restantes_ocr']}** sobreviven a la "
      f"deduplicación (fila 7 del embudo). El resto son actos individuales o administrativos, que no son candidatos al test y por eso no necesitan "
      "revisión visual. Los de actos normativos quedan con `requiere_revision_visual = True`: ninguno entra al test gold sin tu revisión contra el "
      "PDF original (`src/guard.py::exigir_revision_visual` lo hace cumplir). Lista para revisar: `reports/ocr_fragmentos_para_revision.csv`.\n")

    # ------- D. Regla de T2 y escenarios
    A(f"### D. Regla de T2 (≥ {minimo} fragmentos normativos deduplicados) y comparativa de escenarios\n")
    ok_regla = r5["frag_restantes"] >= minimo
    A(f"Con T2 = {T2}: **{r5['frag_restantes']}** fragmentos del pool del gold (actos normativos, sin las normas internas en espera ni los tabulares) posteriores a T2 tras "
      f"deduplicar ({r6['frag_restantes']} si solo se cuenta la parte dispositiva); "
      f"de ellos **{r5['restantes_ocr']}** vienen de PDF leídos por OCR. "
      + ((f"**{r5['frag_restantes']} ≥ {minimo}: se cumple el umbral de fragmentos.** T1/T2 = {T1}/{T2}, **aprobados por la autora el 2026-09-22** "
          f"(`docs/decisiones/eleccion_t1_t2.md`) con la regla del tamaño del gold por escenario de D.2." if cfg["splits"].get("aprobados") else
          f"**{r5['frag_restantes']} ≥ {minimo}: se cumple el umbral de fragmentos. T1/T2 NO se fijan aquí: los fija la autora (`splits.aprobados: false`), y con la regla del tamaño del "
          f"gold por escenario de D.2.**") if ok_regla else
         f"**{r5['frag_restantes']} < {minimo}: no se alcanza el umbral de fragmentos; se presentan los escenarios para que elijas (T1/T2 no se fijan aquí).**") + "\n")
    A(md(comparativa_escenarios(cand, tel_docs, cfg)))
    A("_Documentos y fragmentos = actos normativos con fecha completa posterior a T2, tras deduplicar contra todo el material anterior a "
      "ese T2. Distribución por jerarquía: fragmentos (documentos). «docs en val» = documentos telecom entre T1 y T2 (fecha completa o año)._\n")

    # ------- D.2 Tamaño del gold por escenario
    _ini_d2 = len(L)
    tam, cls = escenarios_gold(cand, tel_docs, cfg)
    tam.to_csv(rep / "escenarios_gold_tamano.csv", index=False, encoding="utf-8-sig")
    cls.to_csv(rep / "escenarios_gold_clases.csv", index=False, encoding="utf-8-sig")
    rg = cfg["muestreo"]["regla_gold"]
    tope_doc = cfg["muestreo"]["tope_por_documento"]
    A(f"### D.2 Tamaño del gold de test por escenario de T2 (objetivo {rg['objetivo']}, tope por documento, MINTEL incluido)\n")
    A(f"**Lectura del tope CONFIRMADA (2026-09-21, 5.ª tanda): {tope_doc} fragmentos fijos por documento**, sea cual sea el tamaño final del gold "
      f"(descarta la lectura alternativa «% del gold final» que se barajaba antes). Más un requisito mínimo de diversidad: el gold de telecom debe "
      f"incluir al menos {rg['minimo_documentos_gold']} documentos distintos. Con esto, cada escenario se clasifica por los documentos disponibles "
      f"en el periodo de test:\n\n"
      f"- **>= {rg['documentos_para_objetivo_pleno']} documentos**: gold de {rg['objetivo']}.\n"
      f"- **{rg['minimo_documentos_gold']} a {rg['documentos_para_objetivo_pleno'] - 1} documentos**: gold de {rg['piso']} a "
      f"{(rg['documentos_para_objetivo_pleno'] - 1) * tope_doc} (documentos × tope); se declara como limitación.\n"
      f"- **< {rg['minimo_documentos_gold']} documentos**: escenario NO viable para el gold principal.\n")
    A(md(tam))
    A(f"**Casos por clase deóntica** (formato «en el gold / máximo posible respetando el tope»: la suma por documento de min(tope, casos de esa clase en el documento)). La clase es la "
      f"**heurística**, no la etiqueta humana: sirve para estimar cuántos casos habrá de cada clase; el sobremuestreo de PROHIBICION y PERMISO usa cuotas que son una hipótesis mía. "
      f"`*` = menos de {rg['minimo_por_clase_para_ic']} casos en el gold: por tu regla, esa clase se reportaría solo de forma descriptiva, sin intervalos de confianza, y se declararía. "
      f"La última columna dice qué clases **no pueden** llegar a {rg['minimo_por_clase_para_ic']} ni cambiando las cuotas (su máximo bajo el tope es menor); las que solo aparecen con `*` sí podrían "
      f"llegar con otras cuotas, a costa de las demás.\n")
    A(md(cls))
    _titulo_t2 = "T1/T2 APROBADOS 2026-09-22 (ver docs/decisiones/eleccion_t1_t2.md)" if cfg["splits"].get("aprobados") else "PROVISIONAL: T1/T2 no están fijados"
    (rep / "escenarios_gold_t2.md").write_text(f"# Tamaño del gold de test por escenario de T2 ({_titulo_t2})" + chr(10) + chr(10)
                                               + chr(10).join(L[_ini_d2:]).replace("### D.2 ", "## ", 1), encoding="utf-8")

    # ------- E. LLM
    A("### E. Modelos (LLM) y subconjunto anti-contaminación — PENDIENTE DE TU APROBACIÓN\n")
    tl, ts, n_comun = tabla_llm(cfg, cand, tel_docs, T2)
    A("Lista mínima (una fila por modelo). Solo fuentes primarias del proveedor: tarjeta del modelo o documentación oficial; ninguna fecha sale de memoria ni de blogs. "
      "Fecha de lanzamiento solo como respaldo cuando no hay cutoff declarado (marcada ESTIMADO).\n")
    A(md(tl.rename(columns={"cutoff declarado": "cutoff de conocimiento declarado", "URL de la fuente": "URL de la fuente primaria",
                            "lanzamiento (respaldo)": "fecha de lanzamiento (respaldo si no hay cutoff declarado)"})[
        ["modelo", "versión exacta", "cutoff de conocimiento declarado", "URL de la fuente primaria", "fecha de lanzamiento (respaldo si no hay cutoff declarado)"]]))
    A("Cálculo del subconjunto anti-contaminación (fecha base + 3 meses, y fragmentos normativos del pool posteriores a esa fecha):\n")
    A(md(tl[["modelo", "tipo", "fecha base", "+3 meses = desde", "fragmentos normativos posteriores", "uso"]]))
    for ex in cfg["anti_contaminacion"].get("excluidos_llm", []):
        A(f"Excluido por decisión de la autora: **{ex['nombre']}** — {ex['motivo']}\n")
    A(f"Regla: cutoff declarado por el proveedor; si no lo declara, fecha de lanzamiento (marcada ESTIMADO); + {cfg['anti_contaminacion']['margen_meses']} meses. "
      "Un cutoff dado solo por mes se toma como el último día del mes. La fecha que gobierna es la del modelo más tardío de la lista final. "
      f"Con la lista propuesta, el subconjunto común (después de {max(tl['+3 meses = desde'])}) tiene **{n_comun}** fragmentos normativos "
      f"({'< ' if n_comun < cfg['anti_contaminacion']['minimo_fragmentos'] else '≥ '}{cfg['anti_contaminacion']['minimo_fragmentos']}): "
      + ("pasaría a análisis secundario y el control principal sería la prueba de perturbación (preparada).\n" if n_comun < cfg['anti_contaminacion']['minimo_fragmentos'] else "se mantiene como análisis principal.\n"))
    A("Sensibilidad: cuánto se corre la fecha según el modelo más reciente que quede en la lista.\n")
    A(md(ts))

    # ------- 1. Detalle
    A("## 1. Detalle para decidir T2\n")
    A(f"### 1.1 Periodo de test (dominio = telecom, fecha ≥ {T2}), pasos de la deduplicación\n")
    filas = []
    for tier, etq_t, solo, etq_a, sn, sd in (
            ("completa", "fecha completa", True, "solo norma (documento tipo norma)", False, False),
            ("completa", "fecha completa", True, "actos normativos", True, False),
            ("completa", "fecha completa", True, "actos normativos, solo parte dispositiva", True, True),
            ("anio", "fecha completa o año", True, "actos normativos", True, False),
            ("completa", "fecha completa", False, "todos los tipos de documento", False, False)):
        filas.append({"dominio": "telecom", "nivel de fecha": etq_t, "alcance": etq_a,
                      **contar_test_periodo(cand, tel_docs, T2, solo, tier, solo_normativo=sn, solo_dispositivo=sd)})
    A(md(pd.DataFrame(filas).rename(columns={
        "docs_en_periodo": "docs en test", "docs_con_fragmentos_restantes": "docs con frag. restantes",
        "frag_candidatos_antes_dedup": "fragmentos candidatos", "casi_dup_de_texto_previo_a_T2": "− casi-dup telecom < T2",
        "casi_dup_de_texto_general": "− casi-dup general", "casi_dup_de_texto_sin_fecha": "− casi-dup docs sin fecha",
        "dup_internos_del_periodo": "− dup internos", "frag_restantes": "**restantes**",
        "restantes_heur_obligacion_o_prohibicion": "heur. obligación/prohibición",
        "restantes_con_marcador_deontico": "con algún marcador deóntico", "restantes_ocr": "de ellos, OCR",
        "docs_restantes_ocr": "docs OCR"})))
    A("_`heur_*` es solo un estimador de distribución, no etiqueta._\n")

    A("### 1.2 PDF con páginas escaneadas (requieren OCR), por dominio\n")
    ocr = proc.assign(estado=proc.estado_texto.fillna("error_apertura")).groupby(["dominio", "estado"]).agg(
        docs=("doc_id", "count"), paginas_escaneadas=("paginas_sin_texto", "sum"), paginas=("n_paginas", "sum")).reset_index()
    ocr["paginas_escaneadas"] = ocr.paginas_escaneadas.astype(int)
    ocr["paginas"] = ocr.paginas.astype(int)
    A(md(ocr.rename(columns={"estado": "estado del texto nativo", "paginas_escaneadas": "páginas escaneadas", "paginas": "páginas"})))
    req = proc[proc.requiere_ocr.fillna(False)]
    filas = []
    for dom, gq in req.groupby("dominio"):
        anios = gq.anio_efectivo.dropna().astype(int)
        filas.append({"dominio": dom, "docs con páginas escaneadas": len(gq),
                      "con fecha completa": int((gq.nivel_fecha == "completa").sum()),
                      "solo año": int((gq.nivel_fecha == "anio").sum()),
                      "sin fecha ni año": int((gq.nivel_fecha == "ninguna").sum()),
                      "año mínimo": int(anios.min()) if len(anios) else "", "año máximo": int(anios.max()) if len(anios) else "",
                      "OCR ejecutado": int(gq.ocr_estado.isin(["aplicado", "baja_confianza", "no_requerido"]).sum()),
                      "OCR pendiente": int((gq.ocr_estado == "pendiente").sum())})
    A(md(pd.DataFrame(filas)))
    cs = proc[proc.codificacion_sospechosa.fillna(False)]
    A(f"Documentos con texto pero codificación sospechosa (U+FFFD o caracteres de uso privado > {cfg['extraccion']['max_frac_ufffd']:.1%}): "
      f"**{len(cs)}** ({', '.join(f'{k}: {v}' for k, v in cs.dominio.value_counts().items()) or 'ninguno'}).\n")

    A("### 1.3 Documentos sin fecha de publicación extraíble, por dominio\n")
    proc["clase_fecha"] = proc.apply(_clase_fecha, axis=1)
    A(md(proc.groupby(["dominio", "clase_fecha"]).size().reset_index(name="docs")))
    c_ro, c_comp, c_nada = "sin fecha RO en membrete", "sin fecha completa", "sin fecha completa ni año"
    sin_ro = proc[~((proc.fecha_ro.notna()) & (proc.fecha_ro_confianza == "alta"))].groupby("dominio").size().reset_index(name=c_ro)
    sin_comp = proc[proc.nivel_fecha != "completa"].groupby("dominio").size().reset_index(name=c_comp)
    sin_todo = proc[proc.nivel_fecha == "ninguna"].groupby("dominio").size().reset_index(name=c_nada)
    tabla = proc.groupby("dominio").size().reset_index(name="PDF únicos")
    for extra in (sin_ro, sin_comp, sin_todo):
        tabla = tabla.merge(extra, on="dominio", how="left")
    A(md(tabla.fillna(0).astype({c_ro: int, c_comp: int, c_nada: int})))
    A("### Nivel de fecha alcanzado\n")
    A(md(proc.groupby(["dominio", "nivel_fecha", "anio_fuente"]).size().reset_index(name="docs")))
    A("_La fecha efectiva ordena el documento en el tiempo: RO (alta) > expedición/firma > fecha completa en el nombre > fecha "
      "de subida al sitio. Una fecha de RO hallada en el cuerpo casi siempre es la cita de otra norma y no se usa. "
      "`fecha_publicacion` (RO con confianza alta) se conserva como campo descriptivo y no asigna split en general._\n")

    A("### 1.4 Sensibilidad a T2 (dominio = telecom, actos normativos; T1 no afecta al test)\n")
    sens = []
    for T2x in cfg["splits"]["sensibilidad_T2"]:
        rc = contar_test_periodo(cand, tel_docs, T2x, True, "completa", solo_normativo=True)
        ra = contar_test_periodo(cand, tel_docs, T2x, True, "anio", solo_normativo=True)
        sens.append({"dominio": "telecom", "T2": str(T2x), "docs (fecha completa)": rc["docs_con_fragmentos_restantes"],
                     "docs (completa o año)": ra["docs_con_fragmentos_restantes"], "fragmentos restantes (completa)": rc["frag_restantes"],
                     "fragmentos restantes (completa o año)": ra["frag_restantes"],
                     "heur. oblig./prohib. (completa)": rc["restantes_heur_obligacion_o_prohibicion"]})
    A(md(pd.DataFrame(sens)))
    A("_Con un T2 que no cae en límite de año (2025-07-01) el nivel «año» no puede ubicar los documentos de ese año; ahí solo vale la fecha completa._\n")

    A("### 1.5 Documentos recientes del corpus local (fecha o año ≥ 2024; los de ARCOTEL descargados: ver 1.6)\n")
    rec = proc[(proc.hi_a >= pd.Timestamp("2024-01-01")) & (proc.origen == "documentacion_local")].copy()
    rec["fecha o año"] = np.where(rec.nivel_fecha == "completa", rec.lo_a.dt.strftime("%Y-%m-%d"),
                                  rec.anio_efectivo.astype("Int64").astype(str) + " (solo año)")
    rec["nombre"] = rec.nombre.str.slice(0, 58)
    rec["split"] = rec.split.fillna("sin split")
    rec["fragmentos candidatos"] = rec.n_candidatos.astype(int)
    A(md(rec.sort_values(["dominio", "hi_a"])[["dominio", "nombre", "tipo_documento", "fecha o año", "split", "estado_texto", "fragmentos candidatos"]]))
    post = tel_docs[(tel_docs.fecha_ultima_modificacion > pd.Timestamp(T1)) & (tel_docs.periodo_con_anio == "train")]
    A(f"Textos consolidados (encabezado Lexis) ubicados en `train` por su fecha de publicación original pero con última "
      f"modificación posterior a T1: **{len(post)}** documento(s) telecom.\n")
    consol = tel_docs[tel_docs.fecha_nombre_archivo > tel_docs.fecha_efectiva + pd.Timedelta(days=180)]
    A(f"Documentos telecom cuya fecha en el nombre del archivo es más de 180 días posterior a su fecha efectiva (posible versión "
      f"consolidada; se dejó la fecha de publicación original): **{len(consol)}**"
      + (": " + "; ".join(f"{r.nombre[:55]} (efectiva {r.fecha_efectiva:%Y-%m-%d}, nombre {r.fecha_nombre_archivo:%Y-%m-%d})" for r in consol.itertuples()) if len(consol) else "")
      + ".\n")
    cerca = tel_docs[tel_docs.acto_normativo & (tel_docs.lo_c >= pd.Timestamp(T2) - pd.Timedelta(days=45)) & (tel_docs.lo_c <= pd.Timestamp(T2) + pd.Timedelta(days=45))]
    A(f"Actos normativos con fecha efectiva a ±45 días de T2 (riesgo de que su publicación en el RO caiga al otro lado del corte): **{len(cerca)}**"
      + (": " + "; ".join(f"{r.nombre[:40]} ({r.lo_c:%Y-%m-%d})" for r in cerca.itertuples()) if len(cerca) else "") + ".\n")

    A("### 1.6 Scraping de ARCOTEL 2025–2026 (Paso 1)\n")
    res = resumen_scraping(cfg)
    if res is None:
        A("_Sin manifiesto: el scraper no se ha ejecutado._\n")
    else:
        tabla_s, info_s = res
        A(md(tabla_s.fillna("").rename(columns={"clase": "clase del acto", "anio": "año (según el listado; ver nota)"})))
        A(f"Eventos del scraper: {info_s['eventos']} · peticiones: {info_s['peticiones']}. Cumple robots.txt (solo veta /wp-admin/), "
          "una conexión, ≥ 2 s entre peticiones y User-Agent identificable; ante 403/429 no reintenta y se detiene. "
          "No se encontró una página de términos de uso enlazada en el sitio. Nota: el año del listado de las resoluciones del Directorio "
          "se tomó al inicio de la fecha de subida; 11 de ellas son de 2023–2024 y en el inventario se fechan por su texto.\n")
        if info_s["clasificacion"]:
            A(md(pd.DataFrame(info_s["clasificacion"])))
            A("_Los actos individuales (habilitaciones y actos de coordinaciones para una empresa o persona concreta) no se descargaron. "
              "Se pueden incluir con `--incluir-actos-individuales`._\n")

    # ------- 2. Inventario descriptivo
    A("## 2. Inventario descriptivo\n")
    no_proc = int((docs.procesado == False).sum())  # noqa: E712
    A(f"Archivos: {len(docs)} · PDF únicos procesados: {len(proc)} · duplicados exactos (mismo hash): "
      f"{int((docs.estado_texto == 'duplicado_exacto').sum())} · **excluidos por no ser PDF: {no_proc}**.\n")
    situacion = np.where(docs.procesado == False, "excluido (" + docs.ext.astype(str) + ")",  # noqa: E712
                         np.where(docs.estado_texto == "duplicado_exacto", "duplicado exacto", "procesado"))
    A(md(docs.assign(situacion=situacion).groupby(["dominio", "origen", "situacion"]).size().reset_index(name="archivos")))
    A("### Archivos excluidos por no ser PDF\n")
    A(f"Criterio de exclusión (protocolo): *{CRITERIO}* No se borró ni se ignoró ninguno: los {no_proc} están en "
      "`reports/descartados.csv` (nombre, ruta, extensión, tamaño, carpeta de origen, observación y alerta).\n")
    desc_todo = escribir_descartados(docs, rep)
    desc = desc_todo[desc_todo.motivo_exclusion == "formato_no_pdf"]
    A(md(desc.groupby(["dominio", "extension"]).agg(archivos=("nombre", "count"), KB=("tamano_bytes", lambda s: int(s.sum() / 1024))).reset_index()))
    al = desc[desc.alerta != ""]
    A(f"Alertas (Word que parece resolución de ARCOTEL o SCE, o borrador, de 2025-2026): **{len(al)}**" +
      (": " + "; ".join(f"`{r.nombre[:60]}` → {r.alerta}" for r in al.itertuples()) if len(al) else "") + ".\n")
    exc = desc_todo[desc_todo.motivo_exclusion != "formato_no_pdf"]
    A("### PDF excluidos del corpus (régimen anterior a la LOT o no son acto normativo)\n")
    A(f"Criterio (protocolo): *{' '.join(cfg['ventana_corpus']['criterio'].split())}* Solo entran actos normativos y sus anexos: estudios de "
      "mercado, estadísticas sectoriales, informes de gestión, sentencias, borradores, títulos habilitantes y las resoluciones individuales o "
      f"administrativas se excluyen. **{len(exc)}** PDF, todos en `reports/descartados.csv` con su motivo (los archivos siguen en disco).\n")
    if len(exc):
        A(md(exc.groupby(["dominio", "motivo_exclusion"]).agg(pdf=("nombre", "count"), MB=("tamano_bytes", lambda s: round(s.sum() / 1048576, 1))).reset_index()))
    sin_tipo = proc[(proc.tipo_documento == "otro") & proc.excluido_motivo.isna()]
    ind = proc[(proc.alcance_acto == "indeterminado") & proc.forma_acto.isin(["resolucion", "norma_tecnica"]) & proc.excluido_motivo.isna() & (proc.n_candidatos.fillna(0) > 0)]
    A(f"Se conservan pero marcados para revisar: **{len(sin_tipo)}** documentos de tipo no reconocido (jerarquía indeterminada) y **{len(ind)}** "
      "resoluciones con texto cuyo alcance no se pudo determinar: no hay evidencia positiva de que no sean normativas, pero no entran al pool del gold.\n")
    A("### Por año (fecha completa o, en su defecto, año del número/nombre)\n")
    proc["anio"] = proc.anio_efectivo.astype("Int64").astype(str).replace("<NA>", "sin año")
    A(md(proc.groupby(["dominio", "anio"]).size().reset_index(name="docs").sort_values(["dominio", "anio"])))
    A("### Por jerarquía (campo de estratificación) y forma del acto\n")
    A(md(proc.groupby(["dominio", "jerarquia"]).size().reset_index(name="docs").sort_values(["dominio", "docs"], ascending=[True, False])))
    A(md(proc.assign(forma_acto=proc.forma_acto.fillna("(sin forma)")).groupby(["dominio", "forma_acto"]).size().reset_index(name="docs").sort_values(["dominio", "docs"], ascending=[True, False])))
    A("### Por tipo de documento (heurístico)\n")
    A(md(proc.groupby(["dominio", "tipo_documento"]).size().reset_index(name="docs").sort_values(["dominio", "docs"], ascending=[True, False])))
    A("### Emisor (dominio telecom)\n")
    A(md(tel_docs.groupby(["dominio", "emisor"]).size().reset_index(name="docs").sort_values("docs", ascending=False)))
    A("### Split por dominio (telecom: por fecha con T1/T2; general: por función y por documento, sin corte temporal)\n")
    A(md(proc.assign(split=proc.split.fillna("sin split")).groupby(["dominio", "split"]).size().reset_index(name="docs")))
    rel = proc[proc.relacion != "ninguna_detectada"].groupby(["dominio", "relacion"]).size().reset_index(name="docs")
    A("### Relación con otras normas detectada en el título/cabecera (heurística)\n")
    A(md(rel))

    # ------- 2b. General: split por función
    A("## 2b. Dominio general: entrenamiento auxiliar y gold fuera de dominio\n")
    A("Sin corte temporal: ningún documento general va a train, val ni test en sentido temporal, tenga fecha o no. La separación "
      "es **por documento** (ninguno aporta fragmentos a los dos grupos), estratificada por jerarquía y determinista (semilla). "
      "`fecha_publicacion` se conserva solo para el análisis descriptivo.\n")
    cg = cand[cand.dominio == "general"]
    resg = cg.groupby("split").agg(fragmentos_candidatos=("frag_id", "count"), docs=("doc_id", "nunique"),
                                   excluidos_aux_train=("excluir_aux_train", "sum"), excluidos_gold_ood=("excluir_gold_ood", "sum")).reset_index()
    resg["excluidos_aux_train"] = resg.excluidos_aux_train.astype(int)
    resg["excluidos_gold_ood"] = resg.excluidos_gold_ood.astype(int)
    A(md(resg.assign(dominio="general")[["dominio", "split", "docs", "fragmentos_candidatos", "excluidos_aux_train", "excluidos_gold_ood"]]))
    ood = gen_docs[gen_docs.split == "gold_ood"]
    A(md(gen_docs.assign(split=gen_docs.split.fillna("sin split")).groupby(["dominio", "jerarquia", "split"]).size().reset_index(name="docs")))
    pool = cg[(cg.split == "gold_ood") & ~cg.excluir_gold_ood]
    A(f"Reserva para el gold_ood: {len(ood)} documento(s) y **{len(pool)}** fragmentos candidatos elegibles (objetivo: "
      f"~{cfg['dominios']['general']['gold_ood_fragmentos']} fragmentos estratificados, que se muestrean en la Fase 2). Se excluyen del "
      "entrenamiento auxiliar los fragmentos que repiten texto de fragmentos telecom del test, y del gold_ood los que repiten "
      "cualquier texto de telecom (dejarían de ser «fuera de dominio»).\n")
    A("> **Advertencia sobre `gold_ood`.** " + " ".join(str(cfg["dominios"]["general"]["advertencia_contaminacion"]).split()) + "\n")

    # ------- 3. Fragmentos
    A("## 3. Fragmentos\n")
    resf = frags.groupby("dominio").agg(fragmentos=("frag_id", "count"), candidatos=("candidato", "sum"),
                                        fragmentados_por_limite=("fragmentado", "sum"),
                                        tokens_p50=("n_tokens", "median"), tokens_p95=("n_tokens", lambda s: int(s.quantile(.95))),
                                        tokens_max=("n_tokens", "max")).reset_index()
    resf["candidatos"] = resf.candidatos.astype(int)
    resf["fragmentados_por_limite"] = resf.fragmentados_por_limite.astype(int)
    resf["tokens_p50"] = resf.tokens_p50.astype(int)
    A(md(resf))
    excede = frags[frags.n_tokens > cfg["segmentacion"]["max_tokens_encoder"]]
    A(f"Fragmentos que aún exceden {cfg['segmentacion']['max_tokens_encoder']} tokens tras la segmentación: **{len(excede)}**.\n")
    A("### Sección del fragmento (candidatos)\n")
    A(md(cand.groupby(["dominio", "seccion"]).size().reset_index(name="fragmentos")))
    A("### Motivos de descarte (no candidatos)\n")
    A(md(frags[~frags.candidato].groupby(["dominio", "motivo_descarte"]).size().reset_index(name="fragmentos")))
    A("### Distribución de la heurística modal en candidatos (solo estimación, no etiqueta)\n")
    A(md(cand.assign(split=cand.split.fillna("sin split")).groupby(["dominio", "split", "heur_modal"]).size().reset_index(name="fragmentos")))
    A("### Estratos disponibles: candidatos por dominio × jerarquía × heur_modal\n")
    A(md(cand.groupby(["dominio", "jerarquia", "heur_modal"]).size().reset_index(name="fragmentos")))

    # ------- 4. Dedup
    A("## 4. Casi-duplicados\n")
    A(md(pd.DataFrame([{"dominio": "todos (solo para deduplicar; los conteos de arriba se separan)", **st_dd}])))
    cruz = cand[cand.grupo >= 0].groupby("grupo").agg(doms=("dominio", lambda s: "+".join(sorted(set(s)))), n=("frag_id", "count"))
    A(md(cruz.groupby("doms").agg(grupos=("n", "count"), fragmentos=("n", "sum")).reset_index()
         .rename(columns={"doms": "dominios que comparten el grupo"})))

    # ------- 5. Listas para completar a mano
    A("## 5. Listas para completar a mano\n")
    cols = ["dominio", "origen", "doc_id", "ruta_relativa", "jerarquia", "forma_acto", "alcance_acto", "tipo_documento", "estado_texto",
            "ocr_estado", "n_paginas", "anio_nombre_archivo", "anio_efectivo", "anio_fuente", "nivel_fecha", "fecha_efectiva",
            "fecha_efectiva_fuente", "cabecera_muestra"]
    proc[proc.nivel_fecha == "ninguna"][cols].to_csv(rep / "fase1_docs_sin_fecha.csv", index=False, encoding="utf-8-sig")
    proc[proc.requiere_ocr.fillna(False)][cols].to_csv(rep / "fase1_docs_requieren_ocr.csv", index=False, encoding="utf-8-sig")
    en_t = proc[(proc.dominio == "telecom") & (proc.hi_a >= pd.Timestamp(T2))]
    en_t[cols + ["numero", "emisor", "verbo_operativo", "acto_normativo", "fecha_ro", "ro_edicion_numero", "n_candidatos"]].to_csv(
        rep / "fase1_docs_periodo_test.csv", index=False, encoding="utf-8-sig")
    sub = proc[proc.estado_texto == "con_texto"]
    muestra = pd.concat([gq.sample(min(len(gq), 25), random_state=cfg["semilla"]) for _, gq in sub.groupby("dominio")])
    muestra[cols + ["numero", "emisor", "fecha_ro", "fecha_ro_evidencia", "fecha_expedicion", "relacion"]].to_csv(
        rep / "fase1_muestra_verificacion.csv", index=False, encoding="utf-8-sig")
    A("- `reports/ocr_fragmentos_para_revision.csv` — fragmentos OCR del periodo de test, para tu revisión visual contra el PDF\n"
      "- `reports/ocr_palabras_criticas.csv` — modales, negaciones y cifras con baja confianza de OCR, con su contexto\n"
      "- `reports/ocr_resumen.csv` — confianza media por documento y por página\n"
      "- `reports/descartados.csv` — archivos no PDF excluidos, con observación y alerta\n"
      "- `reports/fase1_docs_sin_fecha.csv` — documentos sin fecha completa ni año (para completar a mano)\n"
      "- `reports/fase1_docs_requieren_ocr.csv` — PDF con páginas escaneadas\n"
      "- `reports/fase1_docs_periodo_test.csv` — documentos telecom cuyo rango de fechas llega al periodo de test, con verbo y alcance\n"
      "- `reports/fase1_muestra_verificacion.csv` — 25 documentos por dominio para verificar a ojo los metadatos extraídos\n")
    (rep / "fase1_inventario.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
