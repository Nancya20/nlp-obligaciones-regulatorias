"""Lote adicional posterior al corte: 5 normas de ARCOTEL (selección fijada por la investigadora el 2026-11-14: elegibilidad literal, sorteo con semilla 42), fuera de los splits.

Tres pasos, siempre con las normas de `NORMAS` (ya sorteadas; el criterio NO se cambia después de ver el sorteo):
  1. `dedup`: deduplicación contra el corpus con MinHash (Jaccard >= 0,85, parámetros de `config.yaml: dedup`) de los fragmentos dispositivos candidatos de las 5 normas. Lee el corpus SOLO para calcular
     firmas: acceso por `src.guard` con el propósito `post_corte_dedup`; por pantalla y en el informe salen solo conteos y splits, nunca texto.
     CORRECCIÓN DE UN DEFECTO (2026-11-21): hasta entonces el corpus se leía de `fragmentos.parquet` con el filtro «solo candidatos con texto» y, como el texto de test está en `None` (`run_fase1.py:920`), los fragmentos
     de test NO entraron a la comparación aunque este docstring decía lo contrario. Ahora el texto de test se toma de `interim_v2/textos/<doc>.txt` rebanado con `char_start:char_end` (la fuente sin blanquear;
     `corpus_para_dedup`) y la corrida se niega si algún candidato de test queda sin texto. `dedup-final` compara los 31 fragmentos del lote ya congelado y deja la lista de duplicados para excluirlos de la evaluación.
  2. `congelar`: manifiesto con SHA-256 (de cada PDF, de cada fragmento y del conjunto), lotes por norma entera, parejas, adjudicadores y nombres opacos `frag_<10 hex>.txt`. Se escribe ANTES de anotar.
  3. `armar`: un paquete por anotador (documentos, guía v2.2.1, hoja y instructivo rápido v2.2.1, plantilla del proyecto, LEEME, tiempos, dudas, SHA256SUMS) y su ZIP `paquete_postcorte_<usuario>.zip`
     con su `.sha256`: sin códigos A1–A4 ni nombres de otros anotadores. No envía nada.
Los PDF son públicos (ARCOTEL) y están en `data/post_corte/pdf/` con su SHA-256 en `manifiesto.jsonl`; no tocan train, validation, test ni gold. Las huellas se imprimen siempre de un comando.

Uso:  python -m src.analysis.lote_post_corte dedup --salida CARPETA [--registro-accesos reports/test_access.log]
      python -m src.analysis.lote_post_corte dedup-final --salida CARPETA --manifiesto manifest_post_corte.csv --paquetes post_corte/paquetes [--corpus fragmentos.parquet] [--textos interim_v2/textos]
      python -m src.analysis.lote_post_corte congelar --salida CARPETA --gold-privado gold/privado [--manifiesto-publico docs/decisiones/manifiesto_lote_post_corte.csv]
      python -m src.analysis.lote_post_corte armar --salida CARPETA --usuarios usuarios_A1_A4.json --guia G --hoja H --instructivo I --plantilla P --version-guia v2.2.1
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import random
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

from .. import guard
from .paquetes_gold import CODIGOS, PAREJAS, _copiar_zip_determinista, nombres_opacos

PROPOSITO_DEDUP = "post_corte_dedup"
RAIZ = Path(__file__).resolve().parents[2]
PC = RAIZ / "data" / "post_corte"
NORMAS = ("ARCOTEL-2026-0233", "ARCOTEL-2026-0243", "ARCOTEL-2026-0245", "ARCOTEL-2026-0258", "ARCOTEL-2026-0267")     # sorteo semilla 42 (bitácora 2026-11-14 12:15)
SEMILLA = 42
TOPE = 15
UMBRAL_JACCARD = 0.85


class LoteInvalido(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------- fragmentos
def fragmentar_paginas(paginas: list[str], seg: dict, tope: int = TOPE) -> list[str]:
    """Textos de los fragmentos dispositivos candidatos de una norma (segmentador real del proyecto; el contador de tokens es aproximado, 1 token ~ 4 caracteres: el conjunto
    queda fijado por el SHA-256 del texto de cada fragmento en el manifiesto congelado). Con más de `tope` candidatos, se toman `tope` con la semilla 42, en el orden del documento."""
    from ..corpus.limpieza import construir_texto_limpio
    from ..segment.segmentador import es_candidato, segmentar
    texto, mapa = construir_texto_limpio(paginas)
    frs = segmentar(texto, mapa, lambda t: max(1, len(t) // 4), seg["max_tokens_encoder"], seg["margen_tokens"])
    cand = [f["texto"] for f in frs if f.get("seccion") == "dispositivo" and es_candidato(f["texto"], seg["min_caracteres"], seg["min_palabras"])[0]]
    if len(cand) > tope:
        idx = sorted(random.Random(SEMILLA).sample(range(len(cand)), tope))
        cand = [cand[i] for i in idx]
    return cand


def paginas_de_pdf(ruta: Path) -> list[str]:
    import fitz
    with fitz.open(ruta) as doc:
        return [p.get_text() for p in doc]


def cargar_norma(pc: Path, numero: str) -> tuple[dict, list[str]]:
    """(fila del manifiesto con `sha256` verificado contra el archivo, páginas del PDF). Si una norma tiene varias copias (mismo SHA-256), vale la primera; si difieren, error."""
    if not (Path(pc) / "manifiesto.jsonl").is_file():
        raise LoteInvalido(f"no hay manifiesto de la recolección en {pc}")
    filas = [json.loads(l) for l in open(Path(pc) / "manifiesto.jsonl", encoding="utf-8") if l.strip()]
    mias = [f for f in filas if f.get("numero") == numero and f.get("estado") == "ok"]
    if not mias:
        raise LoteInvalido(f"{numero} no está en el manifiesto de la recolección")
    if len({f["sha256"] for f in mias}) != 1:
        raise LoteInvalido(f"{numero} tiene copias con SHA-256 distinto")
    f = mias[0]
    ruta = Path(pc) / "pdf" / f["ruta_local"]
    if sha256_bytes(ruta.read_bytes()) != f["sha256"]:
        raise LoteInvalido(f"{numero}: el PDF en disco no coincide con el SHA-256 del manifiesto")
    return f, paginas_de_pdf(ruta)


def fragmentos_de_normas(pc: Path, normas: tuple[str, ...], seg: dict) -> dict[str, dict]:
    """{norma: {"manifiesto": fila, "textos": [fragmentos]}} para las normas dadas, en orden."""
    out = {}
    for n in normas:
        fila, pag = cargar_norma(pc, n)
        out[n] = {"manifiesto": fila, "textos": fragmentar_paginas(pag, seg)}
    return out


def frag_id(norma: dict, orden: int) -> str:
    return f"pc-{norma['manifiesto']['sha256'][:12]}:{orden:05d}"


def activos(d: dict) -> list[tuple[int, str]]:
    """[(orden, texto)] de la norma sin los fragmentos excluidos (`d["excluidos"]`: órdenes duplicados contra el corpus). El `orden` es el del fragmento en la norma completa y no cambia."""
    ex = d.get("excluidos", set())
    return [(o, t) for o, t in enumerate(d["textos"]) if o not in ex]


def aplicar_exclusiones(datos: dict[str, dict], informe: dict) -> dict[str, dict]:
    """Marca en `datos` los fragmentos que el informe de deduplicación lista como duplicados del corpus (se excluyen del lote)."""
    for d in datos.values():
        d["excluidos"] = set()
    for x in informe.get("fragmentos_duplicados", []):
        if x["norma"] not in datos or x["orden"] >= len(datos[x["norma"]]["textos"]):
            raise LoteInvalido("el informe de deduplicación no corresponde a estas normas")
        datos[x["norma"]]["excluidos"].add(x["orden"])
    return datos


# ---------------------------------------------------------------- deduplicación
def corpus_para_dedup(fragmentos: Path, dir_textos: Path, muestra: int = 300) -> tuple[list[tuple[str, str]], dict]:
    """([(texto, split)], conteos) de TODOS los fragmentos candidatos del corpus, incluidos los de test. `fragmentos.parquet` trae el texto de test en `None` (`run_fase1.py:920`): ese texto se reconstruye de
    `dir_textos/<doc>.txt[char_start:char_end]` (la fuente sin blanquear). Antes de usar la reconstrucción se verifica con una muestra de fragmentos que SÍ traen texto que la rebanada lo reproduce exactamente.
    Se niega si algún candidato de test queda sin texto (nada se omite en silencio). Los conteos no llevan texto."""
    import pyarrow.parquet as pq
    t = pq.read_table(fragmentos, columns=["doc_id", "split", "candidato", "texto", "char_start", "char_end"]).to_pydict()
    cache: dict[str, str | None] = {}

    def doc(d):
        if d not in cache:
            ruta = Path(dir_textos) / f"{d}.txt"
            cache[d] = ruta.read_text(encoding="utf-8") if ruta.is_file() else None
        return cache[d]

    def rebanar(d, a, b):
        full = doc(d)
        return full[int(a):int(b)] if full is not None and a is not None and b is not None else None

    candidatos, reconstruidos, sin_texto = Counter(), Counter(), Counter()
    corpus: list[tuple[str, str]] = []
    verificados = discrepancias = 0
    for d, sp, c, x, a, b in zip(t["doc_id"], t["split"], t["candidato"], t["texto"], t["char_start"], t["char_end"]):
        if not c:
            continue
        candidatos[sp] += 1
        if isinstance(x, str) and x.strip():
            if verificados < muestra:                                     # la rebanada debe reproducir el texto de los fragmentos no protegidos
                r = rebanar(d, a, b)
                if r is not None:
                    verificados += 1
                    discrepancias += r != x
            corpus.append((x, sp))
            continue
        r = rebanar(d, a, b)
        if r is not None and r.strip():
            reconstruidos[sp] += 1
            corpus.append((r, sp))
        else:
            sin_texto[sp] += 1
    if discrepancias:
        raise LoteInvalido(f"la rebanada de textos/<doc>.txt no reproduce el texto de {discrepancias} de {verificados} fragmentos verificados: no se usa para reconstruir el texto de test")
    if sin_texto.get("test"):
        raise LoteInvalido(f"{sin_texto['test']} candidato(s) de test quedan sin texto: la deduplicación no se calcula (nada se omite en silencio)")
    info = {"candidatos_por_split": dict(candidatos), "reconstruidos_de_textos_por_split": dict(reconstruidos), "sin_texto_por_split": dict(sin_texto), "verificados_contra_el_parquet": verificados}
    return corpus, info


def textos_del_lote(manifiesto: Path, paquetes: Path) -> tuple[dict[str, dict[str, str]], list[dict]]:
    """({norma: {frag_id: texto}}, filas del manifiesto) de los fragmentos del lote ya congelado, con el SHA-256 de cada documento verificado contra el manifiesto."""
    with open(manifiesto, encoding="utf-8-sig", newline="") as fh:
        filas = list(csv.DictReader(fh))
    disponibles: dict[str, Path] = {}
    for d in sorted(Path(paquetes).glob("paquete_postcorte_*/documentos")):
        for f in d.glob("frag_*.txt"):
            disponibles.setdefault(f.name, f)
    nuevos: dict[str, dict[str, str]] = {}
    for r in filas:
        ruta = disponibles.get(r["nombre_opaco"])
        if ruta is None:
            raise LoteInvalido(f"falta el documento {r['nombre_opaco']} del lote en los paquetes")
        b = ruta.read_bytes()
        if sha256_bytes(b) != r["sha256"]:
            raise LoteInvalido(f"el documento {r['nombre_opaco']} no coincide con el SHA-256 del manifiesto")
        nuevos.setdefault(r["norma"], {})[r["frag_id"]] = b.decode("utf-8")
    return nuevos, filas


def estado_codigo() -> dict:
    """Commit y árboles de `src` y `tests` del repositorio y si están sin cambios sin commitear: el informe de la deduplicación dice con qué código se calculó."""
    import subprocess

    def git(*a):
        return subprocess.run(["git", *a], cwd=RAIZ, capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "arbol_src": git("rev-parse", "HEAD:src"), "arbol_tests": git("rev-parse", "HEAD:tests"), "limpio": git("status", "--porcelain", "--", "src", "tests") == ""}


def dedup_final(manifiesto: Path, paquetes: Path, fragmentos: Path, dir_textos: Path, cfg_dedup: dict, semilla: int, codigo: dict | None = None) -> tuple[dict, list[str]]:
    """Compara los fragmentos del lote ya congelado con TODO el corpus anterior al corte, incluida la partición de test completa (no solo el gold), con el mismo MinHash. Devuelve (informe con solo conteos,
    frag_ids que son duplicados del corpus y se EXCLUYEN de la evaluación del post-corte)."""
    nuevos, filas = textos_del_lote(manifiesto, paquetes)
    corpus, info = corpus_para_dedup(fragmentos, dir_textos)
    r = dedup(nuevos, corpus, cfg_dedup, semilla)
    por_orden = {(f["norma"], int(f["orden"])): f["frag_id"] for f in filas}
    excluidos = sorted(por_orden[(x["norma"], x["orden"])] for x in r["fragmentos_duplicados"] if (x["norma"], x["orden"]) in por_orden)
    informe = {**{k: v for k, v in r.items() if k != "fragmentos_duplicados"}, "codigo": codigo if codigo is not None else estado_codigo(), "corpus": info, "lote": {"fragmentos": len(filas), "duplicados_excluidos_de_la_evaluacion": len(excluidos)},
               "regla": "los 31 fragmentos del lote frente a todo lo anterior al corte (train, val, toda la partición de test, aux_train, gold_ood y excluidos), MinHash con Jaccard >= 0,85 y tres palabras; los duplicados se excluyen de la evaluación del post-corte"}
    return informe, excluidos


def dedup(nuevos: dict[str, dict[str, str]], corpus: list[tuple[str, str]], cfg_dedup: dict, semilla: int) -> dict:
    """`nuevos`: {norma: {frag_id: texto}}; `corpus`: [(texto, split)]. Devuelve conteos y splits (nunca texto). Un fragmento nuevo es DUPLICADO del corpus si cae en el mismo grupo MinHash/Jaccard que
    algún fragmento del corpus; los duplicados solo entre fragmentos nuevos se cuentan aparte."""
    import numpy as np
    from ..dedup.casi_duplicados import agrupar, normalizar
    ids = [(n, f) for n, fr in nuevos.items() for f in fr]
    textos_nuevos = [nuevos[n][f] for n, f in ids]
    todo = [t for t, _ in corpus] + textos_nuevos
    grupo, st = agrupar(todo, cfg_dedup["shingle_palabras"], cfg_dedup["umbral_jaccard"], cfg_dedup["num_perm"], cfg_dedup["bandas"], cfg_dedup["max_bucket"], semilla)
    nc = len(corpus)
    duplicados: set[tuple[str, int]] = set()
    por_norma = {n: {"fragmentos": len(fr), "duplicados_del_corpus": 0, "duplicados_solo_entre_nuevos": 0, "splits_de_los_duplicados": {}} for n, fr in nuevos.items()}
    miembros: dict[int, list[int]] = {}
    for i, g in enumerate(grupo):
        if g != -1:
            miembros.setdefault(int(g), []).append(i)
    exactos = Counter()
    norm_corpus = {normalizar(t) for t, _ in corpus}
    for k, (n, f) in enumerate(ids):
        i = nc + k
        g = int(grupo[i])
        identico = normalizar(textos_nuevos[k]) in norm_corpus
        if identico:
            exactos[n] += 1
            duplicados.add((n, int(f.rsplit(":", 1)[1])))
        if g == -1:
            continue
        del_corpus = [j for j in miembros[g] if j < nc]
        if del_corpus:
            duplicados.add((n, int(f.rsplit(":", 1)[1])))
            por_norma[n]["duplicados_del_corpus"] += 1
            for sp, c in Counter(corpus[j][1] for j in del_corpus).items():
                por_norma[n]["splits_de_los_duplicados"][sp] = por_norma[n]["splits_de_los_duplicados"].get(sp, 0) + c
        elif len([j for j in miembros[g] if j >= nc]) > 1:
            por_norma[n]["duplicados_solo_entre_nuevos"] += 1
    for n in por_norma:
        por_norma[n]["idénticos_tras_normalizar_en_el_corpus"] = exactos[n]
    return {"umbral_jaccard": cfg_dedup["umbral_jaccard"], "fragmentos_del_corpus_comparados": nc, "estadisticas_agrupar": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in st.items()},
            "por_norma": por_norma, "fragmentos_duplicados": [{"norma": n, "orden": o} for n, o in sorted(duplicados)], "normas_con_duplicados_del_corpus": sorted(n for n, x in por_norma.items() if x["duplicados_del_corpus"] or x["idénticos_tras_normalizar_en_el_corpus"])}


# ---------------------------------------------------------------- asignación
def asignar(tamanos: dict[str, int], base: dict[str, int]) -> dict[str, dict]:
    """Un lote por norma entera, a una pareja distinta (A1–A4, rotativas), con adjudicador fuera de la pareja; minimiza máx − mín de la carga total (la `base` del gold más el lote;
    el adjudicador suma el 20 % de los fragmentos). Determinista: empate por (permutación, adjudicadores) lexicográfico."""
    normas = sorted(tamanos)
    mejor = None
    for perm in itertools.permutations(range(len(PAREJAS)), len(normas)):
        for adj in itertools.product(CODIGOS, repeat=len(normas)):
            if any(adj[i] in PAREJAS[perm[i]] for i in range(len(normas))):
                continue
            carga = dict(base)
            for i, n in enumerate(normas):
                for c in PAREJAS[perm[i]]:
                    carga[c] += tamanos[n]
                carga[adj[i]] += round(0.2 * tamanos[n])
            clave = (max(carga.values()) - min(carga.values()), perm, adj)
            if mejor is None or clave < mejor[0]:
                mejor = (clave, perm, adj, carga)
    _, perm, adj, carga = mejor
    return {n: {"pareja": list(PAREJAS[perm[i]]), "adjudica": adj[i], "fragmentos": tamanos[n]} for i, n in enumerate(normas)} | {"_carga_total": carga}


# ---------------------------------------------------------------- congelar
def congelar(salida: Path, datos: dict[str, dict], base: dict[str, int], usados: set[str]) -> dict:
    """Escribe `privado/manifest_post_corte.csv` y `privado/MANIFIESTO_CONGELADO.json` (con el SHA-256 del conjunto). No sobrescribe un manifiesto existente."""
    priv = Path(salida) / "privado"
    if (priv / "manifest_post_corte.csv").exists():
        raise LoteInvalido("el manifiesto ya está congelado: no se sobrescribe")
    reparto = asignar({n: len(activos(d)) for n, d in datos.items()}, base)
    ids = [frag_id(d, o) for d in datos.values() for o, _ in activos(d)]
    nombres = nombres_opacos(ids, SEMILLA, usados)
    filas = []
    for n, d in datos.items():
        for o, t in activos(d):
            fid = frag_id(d, o)
            b = t.encode("utf-8")
            filas.append({"frag_id": fid, "nombre_opaco": nombres[fid], "sha256": sha256_bytes(b), "bytes": len(b), "norma": n, "orden": o, "sha256_pdf": d["manifiesto"]["sha256"],
                          "pareja": "-".join(reparto[n]["pareja"]), "adjudica": reparto[n]["adjudica"]})
    priv.mkdir(parents=True, exist_ok=True)
    with open(priv / "manifest_post_corte.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    conjunto = sha256_bytes("\n".join(f"{r['frag_id']}\t{r['sha256']}" for r in sorted(filas, key=lambda r: r["frag_id"])).encode("utf-8"))
    info = {"normas": list(datos), "semilla": SEMILLA, "tope_por_norma": TOPE, "fragmentos": len(filas), "conjunto_sha256": conjunto,
            "carga_total_gold_mas_lote": reparto["_carga_total"], "split": "post_corte",
            "fragmentos_excluidos_por_duplicado": sum(len(d.get("excluidos", ())) for d in datos.values()),
            "pdf_sha256": {n: d["manifiesto"]["sha256"] for n, d in datos.items()}}
    (priv / "MANIFIESTO_CONGELADO.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info


def manifiesto_publico(salida: Path, destino: Path) -> None:
    """Copia SIN texto (solo SHA-256 y tamaños) apta para versionar en el repositorio: no incluye parejas, adjudicadores ni nombres opacos."""
    filas = list(csv.DictReader(open(Path(salida) / "privado" / "manifest_post_corte.csv", encoding="utf-8-sig", newline="")))
    destino.parent.mkdir(parents=True, exist_ok=True)
    with open(destino, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["norma", "orden", "sha256_fragmento", "bytes", "sha256_pdf"])
        for r in sorted(filas, key=lambda r: (r["norma"], int(r["orden"]))):
            w.writerow([r["norma"], r["orden"], r["sha256"], r["bytes"], r["sha256_pdf"]])


# ---------------------------------------------------------------- paquetes
ENTREGA = "miércoles 18 de noviembre, 20:00"      # fecha de entrega por defecto; `armar` admite una distinta por código (entregas)


def _leeme(usuario: str, n_docs: int, version_guia: str, entrega: str = ENTREGA) -> str:
    return f"""# Paquete del lote adicional de anotación — {usuario}

**Guía en este paquete: {version_guia}.** Si recibes otra versión antes de empezar, usa la más nueva.

## Qué vas a anotar
- **{n_docs} documentos** (un fragmento por documento, nombres `frag_xxxxxxxxxx.txt`) en la carpeta `documentos/`. Son fragmentos de resoluciones de ARCOTEL; aplica la guía {version_guia}: es la de la etapa anterior más cinco aclaraciones nuevas (criterios 12 a 16 de la sección 6 y una frase del apartado 3.1); léela completa antes de empezar.
- Cada documento lo anota otra persona más; **no comentes tus decisiones con nadie** hasta que la coordinadora lo indique. Tus dudas van en `dudas.md`.

## Fechas
- **Antes de empezar:** haz primero el set de calibración (paquete aparte) y no empieces a anotar este lote antes de terminarlo.
- **Entrega final: {entrega}** (antes, si terminas antes).

## Pasos
1. Abre INCEpTION. Crea un proyecto **NUEVO** desde la plantilla: en la página de inicio pulsa **Import project** y elige `proyecto/gold_plantilla.zip` (trae las capas y los tagsets del esquema aprobado, sin documentos). **No uses un proyecto anterior.**
2. En el proyecto: **Settings → Documents** → importar documentos, formato **Plain text**, y selecciona **todos** los archivos de `documentos/` (Ctrl+A). Comprueba que la lista muestre **{n_docs}** documentos.
3. Anota **siempre con tu propio usuario; nunca como `admin`** (la única excepción es cambiar el estado de un documento en Monitoring, ver el instructivo). En cada documento marca `es_obligacion` (sí o no) en el panel de metadatos; los pares (tipo, destinatario) se crean con el botón **«+»** de `ClasificacionObligacion` (no se selecciona texto), un par por conducta. Un «sí» lleva al menos un par con tipo; un «no» no lleva pares con tipo. Sigue la guía; no uses herramientas de IA ni consultes las normas citadas.
4. Termina cada documento con el **candado** (o `Ctrl+End`).
5. Exporta con **Export backup archive** y, como formato secundario, **UIMA CAS XMI (XML 1.0)**. Antes de enviar, comprueba que el ZIP traiga la carpeta `annotation/`.
6. Envía **sin abrir ni renombrar el contenido** el ZIP como `entrega-postcorte-{usuario}.zip` y `tiempos.csv` como `tiempos-postcorte-{usuario}.csv`, más `dudas.md`, a tu carpeta de SeaDrive.

## Contenido del paquete
`LEEME_lote_adicional.md` · `guia/` · `instructivo/` · `documentos/` · `proyecto/gold_plantilla.zip` · `tiempos.csv` · `dudas.md` · `SHA256SUMS.txt`
"""


def _mensaje(usuario: str, n_docs: int, version_guia: str, entrega: str = ENTREGA) -> str:
    return f"""Hola. Te envío un lote adicional de anotación. Gracias por tu trabajo en la etapa anterior.

TU PAQUETE
- Archivo: paquete_postcorte_{usuario}.zip, en tu carpeta de SeaDrive (la misma de las etapas anteriores). Verifica su huella SHA-256 con el archivo paquete_postcorte_{usuario}.zip.sha256 que va junto a él.
- Contiene {n_docs} documentos (un fragmento por documento), la guía {version_guia}, la hoja rápida y el instructivo rápido {version_guia}, la plantilla del proyecto, tiempos.csv, dudas.md y un LEEME_lote_adicional.md con los pasos.
- La guía {version_guia} y el instructivo rápido de este paquete reemplazan a los anteriores; usa solo estos.
- La guía {version_guia} es la anterior con cinco aclaraciones nuevas (criterios 12 a 16 de la sección 6 y una regla sobre listas); léela completa antes de empezar.

PASOS (completos en LEEME_lote_adicional.md)
1. Crea un proyecto NUEVO en INCEpTION importando proyecto/gold_plantilla.zip (Import project). No uses un proyecto anterior.
2. Settings → Documents: importa los {n_docs} documentos de documentos/ en formato Plain text y comprueba que la lista muestre {n_docs}.
3. Anota siempre con tu propio usuario ({usuario}); nunca como admin. Pares con el «+» de ClasificacionObligacion en el panel de metadatos.
4. Marca cada documento como terminado con el candado.
5. Exporta con «Export backup archive» y formato «UIMA CAS XMI (XML 1.0)»; comprueba que el ZIP traiga la carpeta annotation/.
6. Envía el ZIP sin abrirlo ni renombrar su contenido como entrega-postcorte-{usuario}.zip, y tiempos.csv como tiempos-postcorte-{usuario}.csv, más dudas.md.

FECHAS
- Antes de empezar, haz el set de calibración (paquete aparte); no empieces a anotar este lote antes de terminarlo.
- Entrega final: {entrega} (antes, si terminas antes).

REGLAS
- No comentes casos ni decisiones con nadie hasta que yo lo indique. Tus dudas de criterio van en dudas.md con el nombre del documento.
- No uses herramientas de IA ni consultes las normas citadas.
- Ante cualquier duda de la interfaz, escríbeme y no improvises.
"""


def _escribir_paquete(salida: Path, usuario: str, filas: list[dict], textos: dict[str, bytes], guia: Path, hoja: Path, instructivo: Path, plantilla: Path, version_guia: str, entrega: str = ENTREGA) -> str:
    raiz = Path(salida) / "paquetes" / f"paquete_postcorte_{usuario}"
    if raiz.exists():
        shutil.rmtree(raiz)
    for sub in ("guia", "instructivo", "documentos", "proyecto"):
        (raiz / sub).mkdir(parents=True)
    shutil.copy2(guia, raiz / "guia" / f"guia_anotacion_{version_guia}.md")
    shutil.copy2(hoja, raiz / "guia" / f"hoja_rapida_{version_guia}.md")
    shutil.copy2(instructivo, raiz / "instructivo" / f"instructivo_rapido_{version_guia}.md")
    shutil.copy2(plantilla, raiz / "proyecto" / "gold_plantilla.zip")
    for f in filas:
        (raiz / "documentos" / f["nombre_opaco"]).write_bytes(textos[f["frag_id"]])
    (raiz / "LEEME_lote_adicional.md").write_text(_leeme(usuario, len(filas), version_guia, entrega), encoding="utf-8")
    (raiz / "tiempos.csv").write_text("fecha,hora_inicio,hora_fin,documentos_terminados,observaciones\n", encoding="utf-8")
    (raiz / "dudas.md").write_text("# Lista de dudas\n\nAnota cada duda sin comentarla con nadie. Envía este archivo con tu entrega.\n\n| documento | duda | cómo la resolví con la guía |\n|---|---|---|\n|  |  |  |\n", encoding="utf-8")
    sumas = [f"{sha256_bytes(p.read_bytes())}  {p.relative_to(raiz).as_posix()}" for p in sorted(x for x in raiz.rglob("*") if x.is_file() and x.name != "SHA256SUMS.txt")]
    (raiz / "SHA256SUMS.txt").write_text("\n".join(sumas) + "\n", encoding="utf-8")
    h = _copiar_zip_determinista(raiz, Path(salida) / "paquetes" / f"paquete_postcorte_{usuario}.zip")
    (Path(salida) / "paquetes" / f"paquete_postcorte_{usuario}.zip.sha256").write_text(f"{h}  paquete_postcorte_{usuario}.zip\n", encoding="utf-8")
    return h


def armar(salida: Path, usuarios: dict[str, str], datos: dict[str, dict], guia: Path, hoja: Path, instructivo: Path, plantilla: Path, version_guia: str, entregas: dict[str, str] | None = None) -> dict:
    """Arma los 4 paquetes desde el manifiesto congelado, verificando que cada fragmento recalculado coincida con su SHA-256 congelado. No envía nada."""
    if sorted(usuarios) != sorted(CODIGOS):
        raise LoteInvalido("se esperan los cuatro códigos")
    filas = list(csv.DictReader(open(Path(salida) / "privado" / "manifest_post_corte.csv", encoding="utf-8-sig", newline="")))
    textos = {}
    for n, d in datos.items():
        for o, t in activos(d):
            textos[frag_id(d, o)] = t.encode("utf-8")
    for f in filas:
        if f["frag_id"] not in textos or sha256_bytes(textos[f["frag_id"]]) != f["sha256"]:
            raise LoteInvalido("un fragmento recalculado no coincide con el manifiesto congelado")
    if len(filas) != len(textos):
        raise LoteInvalido("el número de fragmentos recalculados no coincide con el manifiesto congelado")
    huellas = {}
    for c in CODIGOS:
        mias = sorted((f for f in filas if c in f["pareja"].split("-")), key=lambda f: f["nombre_opaco"])
        huellas[c] = _escribir_paquete(Path(salida), usuarios[c], mias, textos, guia, hoja, instructivo, plantilla, version_guia, (entregas or {}).get(c, ENTREGA))
    (Path(salida) / "mensajes_envio").mkdir(exist_ok=True)
    for c in CODIGOS:
        n = sum(1 for f in filas if c in f["pareja"].split("-"))
        (Path(salida) / "mensajes_envio" / f"mensaje_postcorte_{c}.txt").write_text(_mensaje(usuarios[c], n, version_guia, (entregas or {}).get(c, ENTREGA)), encoding="utf-8")
    resumen = Path(salida) / "privado" / "HUELLAS_paquetes.txt"
    resumen.write_text("\n".join(f"{c}  {h}  paquete_postcorte_{usuarios[c]}.zip" for c, h in sorted(huellas.items())) + "\n", encoding="utf-8")
    return {"huellas_paquetes": huellas, "documentos_por_codigo": {c: sum(1 for f in filas if c in f["pareja"].split("-")) for c in CODIGOS}}


# ---------------------------------------------------------------- línea de comandos
def _cfg_y_usados(gold_privado: Path | None, piloto_manifest: Path | None) -> set[str]:
    usados: set[str] = set()
    for p in (gold_privado and Path(gold_privado) / "manifest_gold.csv", piloto_manifest):
        if p and Path(p).exists():
            usados |= {r["nombre_opaco"] for r in csv.DictReader(open(p, encoding="utf-8-sig", newline=""))}
    return usados


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nombre in ("dedup", "dedup-final", "congelar", "armar"):
        p = sub.add_parser(nombre)
        p.add_argument("--salida", type=Path, required=True, help="carpeta FUERA del repositorio (anotacion_externa/post_corte)")
        p.add_argument("--registro-accesos", type=Path)
        p.add_argument("--post-corte", type=Path, default=PC)
    for nombre in ("dedup", "dedup-final"):
        sub.choices[nombre].add_argument("--corpus", type=Path, default=RAIZ / "data" / "interim_v2" / "fragmentos.parquet")
        sub.choices[nombre].add_argument("--textos", type=Path, default=RAIZ / "data" / "interim_v2" / "textos", help="textos completos por documento (fuente sin blanquear del texto de test)")
    sub.choices["dedup-final"].add_argument("--manifiesto", type=Path, required=True, help="manifest_post_corte.csv (privado)")
    sub.choices["dedup-final"].add_argument("--paquetes", type=Path, required=True, help="carpeta post_corte/paquetes")
    c = sub.choices["congelar"]
    c.add_argument("--gold-privado", type=Path, required=True)
    c.add_argument("--manifest-piloto", type=Path)
    c.add_argument("--manifiesto-publico", type=Path)
    a_ = sub.choices["armar"]
    for k in ("usuarios", "guia", "hoja", "instructivo", "plantilla"):
        a_.add_argument(f"--{k}", type=Path, required=True)
    a_.add_argument("--version-guia", required=True)
    a_.add_argument("--entrega", action="append", default=[], metavar="CODIGO=TEXTO", help="fecha de entrega distinta para un código (p. ej. 'A2=jueves 19 de noviembre, 12:00'); el resto usa ENTREGA")
    a = ap.parse_args(argv)
    from ..config import cargar
    cfg = cargar()
    seg = cfg["segmentacion"]
    if a.registro_accesos:
        guard.RUTA_LOG = a.registro_accesos
    try:
        if a.cmd == "dedup-final":
            guard.autorizar_test("post_corte: deduplicación MinHash de los fragmentos del lote ya congelado contra TODO el corpus anterior al corte, incluida la partición de test (solo firmas; sin imprimir texto)", PROPOSITO_DEDUP)
            informe, excluidos = dedup_final(a.manifiesto, a.paquetes, a.corpus, a.textos, cfg["dedup"], cfg["semilla"])
            a.salida.mkdir(parents=True, exist_ok=True)
            (a.salida / "dedup_post_corte_v2.json").write_text(json.dumps(informe, ensure_ascii=False, indent=1), encoding="utf-8")
            (a.salida / "privado").mkdir(parents=True, exist_ok=True)
            (a.salida / "privado" / "excluir_de_la_evaluacion_postcorte.json").write_text(json.dumps({"frag_ids": excluidos}, ensure_ascii=False, indent=1), encoding="utf-8")
            print(json.dumps(informe, ensure_ascii=False, indent=1))
            return 0
        if a.cmd in ("congelar", "armar") and not (a.salida / "dedup_post_corte.json").exists():
            raise LoteInvalido("falta dedup_post_corte.json: la deduplicación va ANTES de congelar y de armar")
        datos = fragmentos_de_normas(a.post_corte, NORMAS, seg)
        if a.cmd == "dedup":
            import pyarrow.parquet as pq
            guard.autorizar_test("post_corte: deduplicación MinHash (solo firmas; sin imprimir texto) de los fragmentos de las 5 normas del lote adicional contra el corpus", PROPOSITO_DEDUP)
            corpus, _ = corpus_para_dedup(a.corpus, a.textos)                     # incluye el texto de test reconstruido de textos/<doc>.txt (corrección del 2026-11-21)
            nuevos = {n: {frag_id(d, o): x for o, x in enumerate(d["textos"])} for n, d in datos.items()}
            r = dedup(nuevos, corpus, cfg["dedup"], cfg["semilla"])
            a.salida.mkdir(parents=True, exist_ok=True)
            (a.salida / "dedup_post_corte.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
            print(json.dumps(r, ensure_ascii=False, indent=1))
            return 1 if r["normas_con_duplicados_del_corpus"] else 0
        if a.cmd in ("congelar", "armar"):
            aplicar_exclusiones(datos, json.loads((a.salida / "dedup_post_corte.json").read_text(encoding="utf-8")))
        if a.cmd == "congelar":
            asig = json.loads((a.gold_privado / "asignacion_gold.json").read_text(encoding="utf-8"))
            info = congelar(a.salida, datos, dict(asig["carga_total_por_anotador"]), _cfg_y_usados(a.gold_privado, a.manifest_piloto))
            if a.manifiesto_publico:
                manifiesto_publico(a.salida, a.manifiesto_publico)
            print(json.dumps(info, ensure_ascii=False, indent=1))
            return 0
        usuarios = json.loads(a.usuarios.read_text(encoding="utf-8"))
        entregas = dict(x.split("=", 1) for x in a.entrega)
        if not set(entregas) <= set(CODIGOS):
            raise LoteInvalido("--entrega solo admite los códigos A1 a A4")
        r = armar(a.salida, usuarios, datos, a.guia, a.hoja, a.instructivo, a.plantilla, a.version_guia, entregas)
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 0
    except LoteInvalido as e:
        print("LOTE NO PROCESADO:", e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
