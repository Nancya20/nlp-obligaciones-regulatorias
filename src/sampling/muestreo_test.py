"""Muestreo del test gold de telecom (Fase 2).

Este módulo SOLO elige qué fragmentos se anotarán. NUNCA genera etiquetas: la clase deóntica heurística (`heur_modal`) se usa únicamente para
estratificar y no viaja a los archivos de anotadores.

Reglas (autora, 2026-09-21):
  - ~200 fragmentos, sin esperar más textos. Ningún documento aporta más del 5 % del gold (tope de 10 fragmentos por documento). Si el pool no alcanza
    con ese tope, NO se relaja en silencio: la muestra queda más corta y el informe muestra qué darían otros topes (decide la autora).
  - Estratificación por jerarquía, emisor y clase deóntica heurística, sobremuestreando PROHIBICION y PERMISO (las clases raras).
  - Ningún fragmento leído por OCR entra sin revisión visual de la autora (`exigir_revision_visual`); los pendientes se listan aparte.
  - Ningún fragmento de un documento confidencial sale en el lote ni en el informe.
  - Depende de la HIPÓTESIS de T2 (no fijada): la muestra y su manifiesto quedan marcados como provisionales.

Entrada: data/interim/pool_gold_telecom.parquet (lo escribe src/run_fase1.py: actos normativos ≥ T2 que sobreviven a la deduplicación).
Salida:  data/sampling/test_telecom_<version>/{muestra.parquet, lote_anotador_A.csv, lote_anotador_B.csv, MANIFEST.json, ocr_pendientes.csv}
         reports/muestreo_test_<version>.md   (solo conteos, sin texto de fragmentos)

Uso:  python -m src.sampling.muestreo_test [--version v0] [--tope N] [--objetivo N] [--etiqueta texto] [--congelar]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import cargar
from ..corpus.confidencial import exigir_citables
from ..guard import autorizar_test, exigir_revision_visual

CLASES = ["prohibicion", "permiso", "obligacion", "potestad", "constitutiva", "ninguna"]
COLUMNAS_ANOTADOR = ["frag_id", "archivo", "pagina", "seccion", "char_start", "char_end", "texto"]      # sin ninguna etiqueta heurística ni estrato


# ------------------------------------------------------------------ entrada
def cargar_pool(interim: Path) -> tuple[pd.DataFrame, dict]:
    autorizar_test("pool_gold_telecom", "fase2_muestreo")
    pool = pd.read_parquet(interim / "pool_gold_telecom.parquet")
    meta = json.loads((interim / "pool_gold_telecom.json").read_text(encoding="utf-8"))
    return pool, meta


def ids_confidenciales(interim: Path) -> set[str]:
    ruta = interim / "documentos_confidenciales.csv"
    return set(pd.read_csv(ruta).doc_id.dropna()) if ruta.exists() and ruta.stat().st_size > 5 else set()


def aplicar_revision_visual(pool: pd.DataFrame, ruta_csv: Path) -> pd.DataFrame:
    """Marca `revision_visual_ok` con lo que la autora escribió (SI) en reports/ocr_fragmentos_para_revision.csv. Sin ese archivo, ninguno está revisado."""
    pool = pool.copy()
    pool["revision_visual_ok"] = False
    if ruta_csv.exists():
        rev = pd.read_csv(ruta_csv, dtype=str, keep_default_na=False)
        ok = set(rev.loc[rev.revision_visual_ok.str.strip().str.upper().isin(["SI", "SÍ", "S"]), "frag_id"])
        pool.loc[pool.frag_id.isin(ok), "revision_visual_ok"] = True
    return pool


def separar_ocr_pendiente(pool: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(elegibles, retenidos): un fragmento OCR sin revisión visual de la autora no puede ser muestreado."""
    pend = (pool.texto_origen == "ocr") & ~pool.revision_visual_ok.fillna(False).astype(bool)
    return pool[~pend].copy(), pool[pend].copy()


# ------------------------------------------------------------------ selección
def objetivos_por_clase(clases_presentes: list[str], n: int, cuotas: dict[str, float]) -> dict[str, float]:
    """Objetivo continuo de fragmentos por clase: n × cuota normalizada entre las clases que existen en el pool."""
    w = {c: float(cuotas.get(c, 0.0)) for c in clases_presentes}
    total = sum(w.values())
    if total <= 0:
        return {c: n / max(1, len(clases_presentes)) for c in clases_presentes}
    return {c: n * v / total for c, v in w.items()}


def maximo_con_porcentaje(por_doc: pd.Series, pct: float = 0.05, objetivo: int = 200) -> tuple[int, int]:
    """Lectura literal del tope («ningún documento aporta más del 5 % del gold»): el mayor N ≤ objetivo tal que, con tope ⌊pct·N⌋ por documento, caben N fragmentos
    (Σ min(⌊pct·N⌋, fragmentos del documento) ≥ N). Devuelve (N, tope); (0, 0) si ningún N cumple (con menos de 1/pct documentos es imposible)."""
    for n in range(objetivo, 0, -1):
        tope = int(pct * n + 1e-9)
        if tope >= 1 and int(por_doc.clip(upper=tope).sum()) >= n:
            return n, tope
    return 0, 0


def estado_regla(n: int, objetivo: int = 200, piso: int = 150) -> str:
    """Regla que la autora aplicará al fijar T2: si llega al objetivo, se mantiene; entre el piso y el objetivo, se baja el objetivo al máximo alcanzable y se declara
    como limitación; por debajo del piso, T2 se mueve a un escenario anterior. Aquí solo se etiqueta; la decisión es de ella."""
    if n >= objetivo:
        return f"alcanza {objetivo}"
    if n >= piso:
        return f"objetivo baja a {n} (limitación)"
    return f"< {piso}: T2 pasaría a un escenario anterior"


def clasificar_por_documentos(n_docs: int, objetivo: int = 200, piso: int = 150, min_docs_pleno: int = 20, min_docs_limite: int = 15) -> dict:
    """Clasifica un escenario de T2 por la cantidad de documentos distintos con algún fragmento elegible en el periodo de test (decisión de la
    autora, 2026-09-21, 5.ª tanda): el tope por documento es SIEMPRE fijo (nunca se lee como «% del gold final»; ver `tope_por_documento`), y el
    gold de telecom debe incluir al menos `min_docs_limite` documentos distintos, sea cual sea su tamaño final.
      - >= min_docs_pleno documentos: alcanza el objetivo completo (con el tope fijo, min_docs_pleno * tope >= objetivo).
      - entre min_docs_limite y min_docs_pleno - 1 documentos: el gold queda entre el piso y lo que den los documentos disponibles bajo el
        tope; se declara como limitación.
      - menos de min_docs_limite documentos: el escenario no es viable para el gold principal (no cumple la diversidad mínima), aunque el
        número de fragmentos del pool sea alto.
    Solo clasifica; no decide T2 (`splits.aprobados` sigue en false hasta que la autora lo confirme)."""
    if n_docs >= min_docs_pleno:
        return {"clasificacion": f">= {min_docs_pleno} documentos", "viable": True, "declarar_limitacion": False,
                "motivo": f"alcanza el objetivo ({objetivo})"}
    if n_docs >= min_docs_limite:
        return {"clasificacion": f"{min_docs_limite}-{min_docs_pleno - 1} documentos", "viable": True, "declarar_limitacion": True,
                "motivo": f"gold entre {piso} y lo que den los documentos disponibles bajo el tope (limitación)"}
    return {"clasificacion": f"< {min_docs_limite} documentos", "viable": False, "declarar_limitacion": True,
            "motivo": f"no alcanza el mínimo de diversidad ({min_docs_limite} documentos distintos): escenario NO viable para el gold principal"}


def capacidad(pool: pd.DataFrame, tope: int) -> int:
    """Máximo de fragmentos que caben con el tope por documento: suma de min(tope, fragmentos del documento)."""
    return int(pool.groupby("doc_id").size().clip(upper=tope).sum())


def _rng_celda(semilla: int, *clave: str) -> np.random.Generator:
    """RNG propio por celda (clase × celda de estratificación), derivado de forma determinista de la semilla base y
    una clave estable — NO de la posición de la celda en un bucle. Hallazgo de la autora, 2026-09-22 (mismo patrón que
    `_rng_estrato()` en `src/run_fase1.py::_split_por_documento()`): `seleccionar()` usaba un único `Generator`
    compartido, consumido en el orden de `groupby(["heur_modal", "celda"])`; un cambio en la composición de una celda
    corría cuántos números aleatorios consumía y desplazaba el sorteo de TODAS las celdas siguientes en ese orden,
    aunque no tuvieran ninguna relación con el cambio. Con un RNG independiente por celda, eso ya no puede pasar."""
    digest = hashlib.sha256(("|".join(clave)).encode("utf-8")).digest()[:8]
    return np.random.default_rng(np.random.SeedSequence([int(semilla), int.from_bytes(digest, "big")]))


def seleccionar(pool: pd.DataFrame, n: int, tope: int, cuotas: dict[str, float], sobremuestreo: list[str], estratificar_por: list[str],
                semilla: int) -> pd.DataFrame:
    """Voraz por déficit: en cada paso toma el estrato (clase × celda de jerarquía/emisor) más por debajo de su objetivo entre los que aún tienen
    fragmentos en documentos bajo el tope; dentro del estrato, del documento con menos fragmentos elegidos (reparte entre documentos). Termina al llegar
    a `n` o cuando ya no queda nada elegible bajo el tope. Devuelve las filas elegidas con `orden_seleccion`, `estrato`, `razon` (cuota / relleno).
    Cada celda (clase, celda de estratificación) sortea con su propio RNG derivado (`_rng_celda`), tanto para barajar sus fragmentos como para
    desempatar entre documentos: una celda nunca puede desplazar el sorteo de otra."""
    pool = pool.sort_values(["doc_id", "orden", "frag_id"]).reset_index(drop=True)
    n = min(n, capacidad(pool, tope))          # las cuotas se reparten sobre lo que REALMENTE cabe bajo el tope: con n = 200 y capacidad 49 las clases raras se comerían todo el cupo
    celdas_cols = [c for c in estratificar_por if c != "heur_modal"]
    pool["celda"] = pool[celdas_cols].astype(str).agg(" | ".join, axis=1) if celdas_cols else "todo"
    clases = [c for c in CLASES if c in set(pool.heur_modal)] + sorted(set(pool.heur_modal) - set(CLASES))
    obj_clase = objetivos_por_clase(clases, n, cuotas)
    prioridad = {c: (0 if c in sobremuestreo else 1) for c in clases}       # a igual déficit se toma primero la clase sobremuestreada
    # objetivo por estrato: el de la clase repartido según la composición de celdas de esa clase en el pool
    obj: dict[tuple[str, str], float] = {}
    disp: dict[tuple[str, str], dict[str, list[int]]] = {}
    rngs: dict[tuple[str, str], np.random.Generator] = {}
    for (c, celda), g in pool.groupby(["heur_modal", "celda"], sort=True):
        obj[(c, celda)] = obj_clase[c] * len(g) / int((pool.heur_modal == c).sum())
        rngs[(c, celda)] = _rng_celda(semilla, c, celda)
        por_doc: dict[str, list[int]] = {}
        for doc, gd in g.groupby("doc_id", sort=True):
            idx = list(gd.index)
            rngs[(c, celda)].shuffle(idx)
            por_doc[doc] = idx
        disp[(c, celda)] = por_doc
    por_doc_tomados: Counter = Counter()
    por_estrato_tomados: Counter = Counter()
    elegidos: list[dict] = []
    claves_orden = sorted(disp)
    while len(elegidos) < n:
        mejor = None
        for k in claves_orden:
            docs_ok = [d for d, idx in disp[k].items() if idx and por_doc_tomados[d] < tope]
            if not docs_ok:
                continue
            deficit = obj[k] - por_estrato_tomados[k]
            rango = (deficit, -prioridad[k[0]])
            if mejor is None or rango > mejor[0]:
                mejor = (rango, k, docs_ok, deficit)
        if mejor is None:
            break
        _, k, docs_ok, deficit = mejor
        menor = min(por_doc_tomados[d] for d in docs_ok)
        empatados = sorted(d for d in docs_ok if por_doc_tomados[d] == menor)
        doc = empatados[int(rngs[k].integers(0, len(empatados)))]
        i = disp[k][doc].pop()
        por_doc_tomados[doc] += 1
        por_estrato_tomados[k] += 1
        elegidos.append({"_i": i, "razon": "cuota" if deficit > 1e-9 else "relleno", "orden_seleccion": len(elegidos) + 1})
    if not elegidos:
        return pool.iloc[0:0].assign(orden_seleccion=[], razon=[], estrato=[])
    sel = pool.loc[[e["_i"] for e in elegidos]].copy()
    sel["orden_seleccion"] = [e["orden_seleccion"] for e in elegidos]
    sel["razon"] = [e["razon"] for e in elegidos]
    sel["estrato"] = sel.celda + " | " + sel.heur_modal
    return sel.drop(columns=["celda"]).sort_values("orden_seleccion").reset_index(drop=True)


def analizar_topes(elegibles: pd.DataFrame, n: int, topes: list[int | None]) -> pd.DataFrame:
    """Qué tamaño de muestra permite cada tope por documento con el pool actual (para que la autora decida; NO se aplica ninguno distinto del configurado)."""
    por_doc = elegibles.groupby("doc_id").size()
    filas = []
    for t in topes:
        tam = int(min(n, por_doc.clip(upper=t).sum() if t else por_doc.sum()))
        # concentración máxima posible: el documento más grande aporta min(t, n_doc) de los `tam`
        mayor = int(min(t or 10 ** 9, por_doc.max(), tam)) if len(por_doc) else 0
        filas.append({"tope_por_documento": t if t else "sin tope", "tamaño_alcanzable": tam, "documentos_minimos_para_el_objetivo": math.ceil(n / t) if t else 1,
                      "documentos_disponibles": int(len(por_doc)), "peso_maximo_de_un_documento": f"{mayor / tam:.0%}" if tam else "—"})
    return pd.DataFrame(filas)


def hash_muestra(m: pd.DataFrame) -> str:
    """sha256 del contenido de la muestra: cada fragmento por su id y el hash de su texto, en orden de id (independiente del orden de las filas)."""
    filas = sorted(f"{r.frag_id}\t{hashlib.sha256(str(r.texto).encode('utf-8')).hexdigest()}" for r in m.itertuples())
    return hashlib.sha256(chr(10).join(filas).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ salida
def _md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    filas = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    filas += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return chr(10).join(filas) + chr(10)


def exportar_lotes(m: pd.DataFrame, nombres: pd.Series, destino: Path, semilla: int) -> None:
    """Un archivo por anotador con el MISMO contenido y orden distinto (semilla propia): sin etiquetas heurísticas, sin estrato, sin orden de selección."""
    base = m.assign(archivo=m.doc_id.map(nombres))[COLUMNAS_ANOTADOR]
    for k, letra in enumerate("AB"):
        orden = np.random.default_rng(semilla + 101 * (k + 1)).permutation(len(base))
        out = base.iloc[orden].copy()
        out["clase_tarea_A"] = ""          # OBLIGACION / PROHIBICION / PERMISO / POTESTAD / CONSTITUTIVA / NINGUNA — la escribe la persona
        out["observaciones"] = ""
        out.to_csv(destino / f"lote_anotador_{letra}.csv", index=False, encoding="utf-8-sig")


def escribir_informe(ruta: Path, cfg: dict, meta_pool: dict, pool: pd.DataFrame, elegibles: pd.DataFrame, retenidos: pd.DataFrame, m: pd.DataFrame, params: dict,
                     topes: pd.DataFrame, nombres: pd.Series, h: str) -> None:
    L: list[str] = []
    A = L.append
    n, tope = params["objetivo"], params["tope"]
    A(f"# Muestreo del test gold de telecom — {params['version']}{' (' + params['etiqueta'] + ')' if params['etiqueta'] else ''}\n")
    if meta_pool["T1_T2_aprobados"]:
        A(f"**T1/T2 APROBADOS** (2026-09-22, `docs/decisiones/eleccion_t1_t2.md`): **T1 = {meta_pool['T1']}, T2 = {meta_pool['T2']}**. "
          f"Esta muestra usa el gold real; **queda pendiente congelarla** (`--congelar`) hasta que la autora la revise. "
          f"Semilla {params['semilla']} · config `{cfg['_hash']}` · pool sha256 `{meta_pool['sha256'][:16]}…` · "
          f"muestra sha256 `{h[:16]}…`. Este informe solo trae conteos: ningún texto de fragmento.\n")
    else:
        A(f"**PROVISIONAL.** Depende de la hipótesis **T2 = {meta_pool['T2']}** (T1/T2 **no** están fijados: se fijan cuando la autora confirme la lista de LLM). "
          f"Si T2 cambia, cambia el pool y hay que remuestrear. Semilla {params['semilla']} · config `{cfg['_hash']}` · pool sha256 `{meta_pool['sha256'][:16]}…` · "
          f"muestra sha256 `{h[:16]}…`. Este informe solo trae conteos: ningún texto de fragmento.\n")
    A("El muestreo **no genera etiquetas**. La clase deóntica heurística se usó solo para estratificar y no está en los lotes de anotación.\n")

    A("## 1. Resultado frente al objetivo\n")
    por_doc = elegibles.groupby("doc_id").size()
    maximo = int(por_doc.clip(upper=tope).sum())
    A(_md(pd.DataFrame([
        ("Objetivo de la autora", n), (f"Tope por documento ({tope / n:.1%} del objetivo)", tope),
        ("Fragmentos del pool (actos normativos ≥ T2, tras deduplicar)", len(pool)), ("… de documentos", pool.doc_id.nunique()),
        ("Retenidos por OCR sin revisión visual", len(retenidos)), ("Elegibles", len(elegibles)), ("… de documentos", elegibles.doc_id.nunique()),
        (f"Máximo alcanzable con el tope de {tope} (suma de min({tope}, elegibles del documento))", maximo),
        ("**Tamaño de la muestra**", f"**{len(m)}**")], columns=["concepto", "valor"])))
    if len(m) < n:
        A(f"> **La muestra queda en {len(m)} de {n}.** El tope de {tope} por documento con {elegibles.doc_id.nunique()} documento(s) elegible(s) no permite más: "
          f"para llegar a {n} con ese tope harían falta al menos {math.ceil(n / tope)} documentos. No se relajó el tope. Opciones (decide la autora): "
          f"conseguir más documentos posteriores a T2 (las ediciones históricas del RO ya descargadas son anteriores a T2: no agregan documentos al periodo de test y, al servir de "
          f"referencia para deduplicar, pueden reducir el pool), bajar el objetivo, o fijar otro tope declarándolo como limitación. Qué daría cada tope con el pool actual:\n")
        A(_md(topes))
    else:
        A("El pool permite llegar al objetivo con el tope configurado.\n")

    A("## 2. Documentos\n")
    d = pool.groupby("doc_id").agg(pool=("frag_id", "count")).join(elegibles.groupby("doc_id").size().rename("elegibles")).join(
        m.groupby("doc_id").size().rename("en_la_muestra")).fillna(0).astype(int)
    d["archivo"] = [str(nombres.get(i, i))[:60] for i in d.index]
    d["peso_en_la_muestra"] = [f"{v / len(m):.0%}" if len(m) else "—" for v in d.en_la_muestra]
    A(_md(d.reset_index(drop=True)[["archivo", "pool", "elegibles", "en_la_muestra", "peso_en_la_muestra"]]))

    A("## 3. Estratos: pool vs muestra\n")
    for col, titulo in (("heur_modal", "Clase deóntica heurística (solo para estratificar; **no** es etiqueta)"), ("jerarquia", "Jerarquía"), ("emisor", "Emisor"), ("seccion", "Sección del acto")):
        t = pd.DataFrame({"pool": pool.groupby(col).size(), "elegibles": elegibles.groupby(col).size(), "muestra": m.groupby(col).size()}).fillna(0).astype(int)
        t["% del pool"] = (t.pool / max(1, t.pool.sum())).map("{:.0%}".format)
        t["% de la muestra"] = (t.muestra / max(1, t.muestra.sum())).map("{:.0%}".format)
        A(f"**{titulo}**\n")
        A(_md(t.reset_index().rename(columns={col: col})))
    obj = objetivos_por_clase([c for c in CLASES if c in set(pool.heur_modal)], min(n, capacidad(elegibles, tope)), params["cuotas"])
    lo = pd.DataFrame({"objetivo (hipótesis de cuota)": {c: round(v, 1) for c, v in obj.items()}, "lograda": m.groupby("heur_modal").size()}).fillna(0)
    lo["disponible en el pool"] = pool.groupby("heur_modal").size()
    A(f"**Cuotas por clase heurística** (repartidas sobre los {min(n, capacidad(elegibles, tope))} fragmentos que caben bajo el tope; sobremuestreo de " + " y ".join(f"`{c}`" for c in params["sobremuestreo"]) + "; las cuotas son una hipótesis a revisar):\n")
    A(_md(lo.reset_index().rename(columns={"index": "clase"})))
    A(f"Motivo de selección: {dict(Counter(m.razon))} (`relleno` = ya no quedaba en las clases con cuota bajo el tope, se completó con lo elegible).\n")

    A("## 4. OCR\n")
    if len(retenidos):
        r = retenidos.groupby("doc_id").size().rename("retenidos").reset_index()
        r["archivo"] = r.doc_id.map(nombres).str.slice(0, 60)
        A(f"**{len(retenidos)}** fragmentos leídos por OCR quedan fuera hasta que la autora los revise contra el PDF original "
          f"(`reports/ocr_fragmentos_para_revision.csv`, columna `revision_visual_ok` = SI). Al revisarlos, se vuelve a correr el muestreo.\n")
        A(_md(r[["archivo", "retenidos"]]))
    else:
        A("Ningún fragmento OCR pendiente de revisión visual en el pool.\n")

    A("## 5. Reproducibilidad\n")
    A(f"`python -m src.sampling.muestreo_test --version {params['version']} --tope {tope} --objetivo {n}` con semilla {params['semilla']} y el mismo "
      "`pool_gold_telecom.parquet` regenera exactamente esta muestra (verificar el hash de la muestra en `MANIFEST.json`).\n")
    ruta.write_text(chr(10).join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Muestreo del test gold de telecom (no genera etiquetas)")
    ap.add_argument("--version", default="v0")
    ap.add_argument("--objetivo", type=int, default=None)
    ap.add_argument("--tope", type=int, default=None, help="tope por documento (por defecto el de config; cambiarlo requiere aprobación de la autora)")
    ap.add_argument("--etiqueta", default="", help="texto que se antepone en el informe (p. ej. «variante con tope relajado, pendiente de aprobación»)")
    ap.add_argument("--congelar", action="store_true", help="marca la versión como congelada: ya no se puede sobrescribir")
    args = ap.parse_args()
    cfg = cargar()
    raiz: Path = cfg["_raiz"]
    m_cfg = cfg["muestreo"]
    n = args.objetivo or int(m_cfg["gold_fragmentos"]["telecom"])
    tope = args.tope or int(m_cfg["tope_por_documento"])
    semilla = int(cfg["semilla"])
    interim = raiz / "data" / "interim"
    destino = raiz / "data" / "sampling" / f"test_telecom_{args.version}"
    man = destino / "MANIFEST.json"
    if man.exists() and json.loads(man.read_text(encoding="utf-8")).get("estado") == "congelada":
        raise SystemExit(f"{destino.name} está congelada: crea otra versión (--version v1).")

    pool, meta_pool = cargar_pool(interim)
    conf = ids_confidenciales(interim)
    exigir_citables(pool, conf, donde="pool del gold")
    docs = pd.read_parquet(interim / "inventario_docs.parquet")
    nombres = docs.dropna(subset=["doc_id"]).drop_duplicates("doc_id").set_index("doc_id").nombre
    pool = aplicar_revision_visual(pool, raiz / "reports" / "ocr_fragmentos_para_revision.csv")
    elegibles, retenidos = separar_ocr_pendiente(pool)
    m = seleccionar(elegibles, n, tope, m_cfg["cuotas_heur_modal"], m_cfg["sobremuestreo"], m_cfg["estratificar_por"], semilla)

    exigir_revision_visual(m)                                          # precondición dura: ningún OCR sin revisión visual
    exigir_citables(m, conf, donde="muestra")
    assert (m.groupby("doc_id").size() <= tope).all(), "un documento supera el tope"
    assert m.frag_id.is_unique
    minimo_docs = int(m_cfg["regla_gold"]["minimo_documentos_gold"])
    if len(m) >= int(m_cfg["regla_gold"]["piso"]):                     # solo exige diversidad a un gold que ya alcanza el piso (decisión de la autora, 2026-09-21)
        assert m.doc_id.nunique() >= minimo_docs, (
            f"el gold no cumple la diversidad mínima: {m.doc_id.nunique()} documentos distintos (mínimo {minimo_docs})")

    destino.mkdir(parents=True, exist_ok=True)
    m.to_parquet(destino / "muestra.parquet")
    exportar_lotes(m, nombres, destino, semilla)
    retenidos.assign(archivo=retenidos.doc_id.map(nombres))[["frag_id", "archivo", "pagina", "seccion"]].to_csv(destino / "ocr_pendientes.csv", index=False, encoding="utf-8-sig")
    h = hash_muestra(m)
    topes = analizar_topes(elegibles, n, [tope, 15, 20, 25, 40, None])
    params = {"version": args.version, "etiqueta": args.etiqueta, "objetivo": n, "tope": tope, "semilla": semilla, "cuotas": m_cfg["cuotas_heur_modal"],
              "sobremuestreo": m_cfg["sobremuestreo"], "estratificar_por": m_cfg["estratificar_por"]}
    manifiesto = {"version": args.version, "estado": "congelada" if args.congelar else "borrador", "fecha": dt.datetime.now().isoformat(timespec="seconds"),
                  "provisional_por_T2": not meta_pool["T1_T2_aprobados"], "T1": meta_pool["T1"], "T2": meta_pool["T2"], "config_hash": cfg["_hash"],
                  "pool_sha256": meta_pool["sha256"], "muestra_sha256": h, "parametros": params, "tamaño": int(len(m)), "documentos": int(m.doc_id.nunique()),
                  "por_clase_heuristica": {k: int(v) for k, v in m.groupby("heur_modal").size().items()},
                  "por_documento": {k: int(v) for k, v in m.groupby("doc_id").size().items()},
                  "ocr_retenidos_sin_revision": int(len(retenidos)), "guard": "fase2_muestreo (reports/test_access.log)",
                  "nota": "El muestreo no genera etiquetas. Las etiquetas heurísticas no viajan a los lotes de anotadores."}
    man.write_text(json.dumps(manifiesto, indent=2, ensure_ascii=False), encoding="utf-8")
    escribir_informe(raiz / "reports" / f"muestreo_test_{args.version}.md", cfg, meta_pool, pool, elegibles, retenidos, m, params, topes, nombres, h)
    print(f"muestra {args.version}: {len(m)} de {n} (tope {tope}/documento; {m.doc_id.nunique()} documentos; pool {len(pool)}, retenidos OCR {len(retenidos)}) · sha256 {h[:16]}")


if __name__ == "__main__":
    main()
