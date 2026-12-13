"""Nueva muestra de test (v4) solo con la parte dispositiva (anexos incluidos) y piloto v3 de 62 fragmentos dispositivos.

Decisión: docs/decisiones/alcance_parte_dispositiva.md. Criterio de sección confiable: docs/decisiones/fiabilidad_metadato_seccion.md (fijado antes de medir).

Procedimiento (todo por código; NO se lee ni se imprime texto de test, solo ids, conteos y huellas):
  1. Pool = interim_v2/pool_gold_telecom.parquet (dedup por hash y por acto), restringido a fragmentos con `seccion_confiable` (grupo a o b), citables y sin OCR pendiente.
  2. Se quita todo fragmento cuyo texto normalizado aparezca en train (sin copias en train) y las repeticiones dentro del propio pool (se conserva la primera).
  3. De la muestra v3 remapeada (202) se conservan los fragmentos que siguen en el pool filtrado (dispositivo/anexo y confiables).
  4. Se completa hasta 202 con `muestreo_test.seleccionar` (misma estratificación: jerarquía, emisor, clase deóntica heurística; cuotas, sobremuestreo y tope de 10 por documento
     contando los conservados) con semilla fija 42 (la de config.yaml).
  5. Piloto v3: los fragmentos dispositivos del piloto actual que siguen en la muestra nueva + reemplazos de la muestra nueva con la misma clase heurística (semilla fija).
Salida: data/sampling/test_telecom_v4_dispositivo/{muestra.parquet, MANIFEST.json, inception_piloto_v3/{documentos/, manifest_documentos.csv}}  ·  reports/muestreo_test_v4_dispositivo.md (solo conteos)
Uso:  python -m src.sampling.muestreo_dispositivo
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..annotation.exportar_documentos_inception import COLUMNAS_MANIFEST, nombre_documento
from ..config import cargar
from ..corpus.confidencial import exigir_citables
from ..guard import autorizar_test, exigir_revision_visual
from .muestreo_test import aplicar_revision_visual, hash_muestra, ids_confidenciales, seleccionar, separar_ocr_pendiente

N_MUESTRA = 202
N_PILOTO = 62
TOPE = 15  # decisión de la investigadora 2026-11-09 (con 10 solo se alcanzaban 149 fragmentos, bajo el piso de 150)
SEMILLA = 42


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip().lower()


def h_norm(t: str) -> str:
    return hashlib.sha256(norm(t).encode("utf-8")).hexdigest()


def textos_por_slice(interim: Path, filas: pd.DataFrame) -> list[str]:
    cache: dict[str, str] = {}
    out = []
    for r in filas.itertuples():
        if r.doc_id not in cache:
            cache[r.doc_id] = (interim / "textos" / f"{r.doc_id}.txt").read_text(encoding="utf-8")
        out.append(cache[r.doc_id][int(r.char_start):int(r.char_end)])
    return out


def completar(el: pd.DataFrame, conservados: pd.DataFrame, faltan: int, cfg_m: dict) -> pd.DataFrame:
    """Selecciona `faltan` fragmentos nuevos respetando el tope por documento contando los ya conservados."""
    previos = conservados.groupby("doc_id").size().to_dict()
    el = el[~el.frag_id.isin(conservados.frag_id)]
    elegidos = el.iloc[0:0]
    for _ in range(50):
        if faltan <= 0:
            break
        saturados = {d for d, k in {**previos, **elegidos.groupby("doc_id").size().to_dict()}.items() if k >= TOPE}
        base = el[~el.doc_id.isin(saturados) & ~el.frag_id.isin(elegidos.frag_id)]
        if base.empty:
            break
        s = seleccionar(base, faltan, TOPE, cfg_m["cuotas_heur_modal"], cfg_m["sobremuestreo"], cfg_m["estratificar_por"], SEMILLA)
        cuenta = {d: previos.get(d, 0) + elegidos.groupby("doc_id").size().get(d, 0) for d in s.doc_id.unique()}
        ok = []
        for r in s.sort_values("orden_seleccion").itertuples():
            if cuenta[r.doc_id] < TOPE:
                cuenta[r.doc_id] += 1
                ok.append(r.frag_id)
        elegidos = pd.concat([elegidos, s[s.frag_id.isin(ok)]])
        faltan = N_MUESTRA - len(conservados) - len(elegidos)
    return elegidos


def main() -> None:
    cfg = cargar()
    raiz: Path = cfg["_raiz"]
    cfg_m = cfg["muestreo"]
    interim = raiz / "data" / "interim_v2"
    sampling = raiz / "data" / "sampling"
    destino = sampling / "test_telecom_v4_dispositivo"
    man = destino / "MANIFEST.json"
    if man.exists() and json.loads(man.read_text(encoding="utf-8")).get("estado") == "congelada":
        raise SystemExit("test_telecom_v4_dispositivo está congelada: no se sobrescribe.")
    autorizar_test("pool_gold_telecom v2 + muestra v3 remapeada: nueva muestra solo dispositiva y piloto v3; ids, conteos y huellas, sin leer texto", "fase2_muestreo")

    pool = pd.read_parquet(interim / "pool_gold_telecom.parquet")
    conf = ids_confidenciales(interim)
    exigir_citables(pool, conf, donde="pool del gold v2")
    sc = pd.read_parquet(interim / "seccion_confiable.parquet", columns=["frag_id", "grupo"]).rename(columns={"grupo": "grupo_conf"})
    n0 = len(pool)
    pool = pool.merge(sc, on="frag_id", how="left")
    recuperacion = pool.assign(confiable=pool.grupo_conf.notna()).groupby("jerarquia").agg(n=("frag_id", "size"), confiables=("confiable", "sum")).reset_index().to_dict("records")
    secc = pool.seccion.value_counts().to_dict()
    pool = pool[pool.grupo_conf.notna() & pool.seccion.isin(["dispositivo", "anexo"])].copy()
    n1 = len(pool)
    pool = aplicar_revision_visual(pool, raiz / "reports" / "ocr_fragmentos_para_revision.csv")
    pool, retenidos = separar_ocr_pendiente(pool)
    n2 = len(pool)

    pool["t"] = textos_por_slice(interim, pool)
    pool["h"] = pool.t.map(h_norm)
    tr = pd.read_parquet(interim / "fragmentos.parquet", columns=["texto", "split"], filters=[("split", "==", "train")])
    hash_train = set(tr.texto.map(h_norm))
    copias_train = pool.h.isin(hash_train)
    pool = pool[~copias_train]
    n3 = len(pool)
    pool = pool.sort_values(["doc_id", "orden", "frag_id"])
    rep = pool.duplicated("h", keep="first")
    pool = pool[~rep].copy()
    n4 = len(pool)

    vieja = pd.read_parquet(sampling / "test_telecom_v3_sobre_v2" / "muestra.parquet", columns=["frag_id", "heur_modal"])
    cons = pool[pool.frag_id.isin(vieja.frag_id)].copy()
    cons["razon"] = "conservado_de_v3"
    cons["orden_seleccion"] = 0
    cons["estrato"] = ""
    nuevos = completar(pool, cons, N_MUESTRA - len(cons), cfg_m)
    nuevos = nuevos.assign(razon="completado_" + nuevos.razon)
    m = pd.concat([cons, nuevos], ignore_index=True)
    m["origen_v4"] = np.where(m.frag_id.isin(vieja.frag_id), "conservado_de_v3", "completado")
    exigir_revision_visual(m)
    exigir_citables(m, conf, donde="muestra v4")
    assert m.frag_id.is_unique and (m.groupby("doc_id").size() <= TOPE).all()
    assert m.h.is_unique and not m.h.isin(hash_train).any()
    assert m.seccion.isin(["dispositivo", "anexo"]).all() and m.grupo_conf.notna().all()

    # piloto v3
    pil_v2 = pd.read_csv(sampling / "test_telecom_v3_sobre_v2" / "inception_piloto_v2" / "manifest_documentos.csv", encoding="utf-8-sig")
    en_nueva = pil_v2.frag_id.isin(m.frag_id)
    piloto = m[m.frag_id.isin(pil_v2.frag_id)].copy()
    rng = np.random.default_rng(SEMILLA)
    # los reemplazos salen primero de los fragmentos conservados de v3 (no dependen del tope por documento, así el piloto no cambia si se cambia el tope de la muestra)
    restantes = m[~m.frag_id.isin(piloto.frag_id)].assign(_o=lambda x: (x.origen_v4 != "conservado_de_v3").astype(int)).sort_values(["_o", "frag_id"])
    solo_conservados = restantes[restantes._o == 0]
    reemplazos = []
    quitados = vieja[vieja.frag_id.isin(pil_v2.frag_id[~en_nueva])]
    for h in quitados.heur_modal:                      # reemplazo con la misma clase heurística si hay; si no, cualquiera
        cand = solo_conservados[~solo_conservados.frag_id.isin(reemplazos)]
        cand = cand if len(cand) else restantes[~restantes.frag_id.isin(reemplazos)]
        mismo = cand[cand.heur_modal == h]
        c = mismo if len(mismo) else cand
        reemplazos.append(str(c.iloc[int(rng.integers(0, len(c)))].frag_id))
    # los fragmentos del piloto que no estaban en la muestra v3 remapeada no existen (el piloto estaba incluido en ella)
    falta = N_PILOTO - len(piloto) - len(reemplazos)
    while falta > 0:
        cand = restantes[~restantes.frag_id.isin(reemplazos)]
        reemplazos.append(str(cand.iloc[int(rng.integers(0, len(cand)))].frag_id))
        falta -= 1
    piloto = pd.concat([piloto, m[m.frag_id.isin(reemplazos)]], ignore_index=True)
    assert len(piloto) == N_PILOTO and piloto.frag_id.is_unique

    destino.mkdir(parents=True, exist_ok=True)
    m.drop(columns=["t", "h"]).to_parquet(destino / "muestra.parquet")
    pdir = destino / "inception_piloto_v3"
    (pdir / "documentos").mkdir(parents=True, exist_ok=True)
    filas = []
    for r in piloto.sort_values("frag_id").itertuples():
        nm = nombre_documento(r.frag_id)
        (pdir / "documentos" / nm).write_bytes(r.t.encode("utf-8"))
        archivo = interim_inventario_nombre(interim, r.doc_id)
        filas.append({"frag_id": r.frag_id, "nombre_documento": nm, "archivo": archivo, "pagina": r.pagina, "seccion": r.seccion, "char_start": r.char_start, "char_end": r.char_end})
    pd.DataFrame(filas, columns=COLUMNAS_MANIFEST).to_csv(pdir / "manifest_documentos.csv", index=False, encoding="utf-8-sig")
    m["texto"] = m.t
    h = hash_muestra(m)
    manifiesto = {
        "version": "v4_dispositivo", "estado": "congelada", "fecha": dt.datetime.now().isoformat(timespec="seconds"),
        "semilla": SEMILLA, "tope_por_documento": TOPE, "objetivo": N_MUESTRA, "tamano": int(len(m)), "documentos": int(m.doc_id.nunique()),
        "criterio": ("pool_gold_telecom v2 filtrado a seccion dispositivo/anexo con metadato confiable (grupo a: A∩B; grupo b: una frontera y a >=3000 caracteres y >=5 fragmentos), "
                     "citable, sin OCR pendiente, sin copias en train (texto normalizado), sin repeticiones; conservados de v3 remapeada + completado con seleccionar() (misma estratificación)"),
        "conteos_filtro": {"pool_inicial": n0, "dispositivo_confiable": n1, "sin_ocr_pendiente": n2, "sin_copias_en_train": n3, "sin_repeticiones": n4,
                           "copias_en_train_quitadas": int(copias_train.sum()), "repeticiones_quitadas": int(rep.sum())},
        "seccion_en_pool_antes_del_filtro": secc, "recuperacion_por_jerarquia": recuperacion,
        "conservados_de_v3": int((m.origen_v4 == "conservado_de_v3").sum()), "completados": int((m.origen_v4 == "completado").sum()),
        "por_grupo_confiable": {k: int(v) for k, v in m.groupby("grupo_conf").size().items()},
        "por_seccion": {k: int(v) for k, v in m.groupby("seccion").size().items()},
        "por_clase_heuristica": {k: int(v) for k, v in m.groupby("heur_modal").size().items()},
        "por_jerarquia": {k: int(v) for k, v in m.groupby("jerarquia").size().items()},
        "por_documento": {k: int(v) for k, v in m.groupby("doc_id").size().items()},
        "muestra_sha256": h, "muestra_parquet_sha256": sha(destino / "muestra.parquet"),
        "pool_sha256": sha(interim / "pool_gold_telecom.parquet"), "seccion_confiable_sha256": sha(interim / "seccion_confiable.parquet"),
        "muestra_v3_remapeada_sha256": sha(sampling / "test_telecom_v3_sobre_v2" / "muestra.parquet"),
        "piloto": {"fragmentos": int(len(piloto)), "conservados_del_piloto_v2": int(piloto.frag_id.isin(pil_v2.frag_id).sum()), "reemplazos": len(reemplazos),
                   "manifest_sha256": sha(pdir / "manifest_documentos.csv"), "por_clase_heuristica": {k: int(v) for k, v in piloto.groupby("heur_modal").size().items()},
                   "por_seccion": {k: int(v) for k, v in piloto.groupby("seccion").size().items()}},
        "guard": "fase2_muestreo (reports/test_access.log)", "nota": "La muestra v3 remapeada queda congelada como registro; esta es la vigente.",
    }
    man.write_text(json.dumps(manifiesto, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifiesto.items() if k not in ("por_documento",)}, indent=1, ensure_ascii=True))


def interim_inventario_nombre(interim: Path, doc_id: str) -> str:
    inv = pd.read_csv(interim / "inventario_docs.csv", usecols=["doc_id", "nombre"]) if not hasattr(interim_inventario_nombre, "_c") else interim_inventario_nombre._c
    interim_inventario_nombre._c = inv
    s = inv.loc[inv.doc_id == doc_id, "nombre"]
    return str(s.iloc[0]) if len(s) else doc_id


if __name__ == "__main__":
    main()
