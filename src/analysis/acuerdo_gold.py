"""Acuerdo del gold por parejas rotativas y listas de adjudicación (sin etiquetas ni texto por pantalla).

Cada fragmento del gold lo anotan DOS anotadores (la pareja de su lote, `manifest_gold.csv`) y lo adjudica un tercero que no está en la pareja. Aquí, sobre los exports FINAL de los cuatro anotadores:
  1. se lee, por anotador y fragmento, `es_obligacion`, los tipos y los destinatarios, y las reglas de consistencia violadas (R0–R9, `consistencia_piloto`), sin pasar por el importador;
  2. los casos (b) que queden se tratan con una POLÍTICA (parámetro; la decisión es de la investigadora y debe fijarse ANTES de ver etiquetas):
       `por_eje` (por defecto, como el piloto, decisión 5 por eje): R6 y R8 → el `es_obligacion` cuenta y se excluye solo del eje `tipo`; R9, R0, R1, R2 y R3 → se excluye de ambos ejes;
       `unidad_completa`: cualquier caso (b) excluye el fragmento de ambos ejes para ese anotador. Las reglas de clase (a) (R4, R5, R7) se resuelven solas y no excluyen nada;
  3. κ de Cohen POR PAREJA de `es_obligacion` y de `tipo` (este, sobre los fragmentos con «sí» de los dos y tipo comparable), κ de Fleiss AGRUPADO de `es_obligacion` y de `tipo` (cada fragmento tiene exactamente dos
     valoraciones) con IC 95 % bootstrap por DOCUMENTO (percentil 2,5–97,5, 2000 réplicas, semilla 20261113), y α de Krippendorff con MASI de los destinatarios (agrupado). Sin umbral nuevo; el de 0,70 del plan
     se aplica al κ agrupado de `es_obligacion` y `tipo`;
  4. la lista de adjudicación: fragmentos en los que la pareja no coincide en algún eje o en los que algún eje no es comparable por una exclusión; por adjudicador (código), con los NOMBRES `frag_…` y sin etiquetas
     ni el eje del desacuerdo (adjudicación a ciegas, que es el valor por defecto recomendado; la decisión de cómo adjudica —a ciegas o viendo las dos etiquetas, y en qué formato— es de la investigadora).
Salidas FUERA del repositorio: `acuerdo_gold.json` (solo conteos y cifras), `adjudicacion_gold.csv` (privado: `frag_id`, nombre, lote, pareja, adjudica, ejes del desacuerdo), y `adjudicacion_lista_<código>.txt` (solo nombres).
Acceso por `src.guard` con el propósito `gold_acuerdo` (lee las etiquetas del gold; requiere aprobación previa de la investigadora para cada corrida real). No abre el gold congelado.

Uso:  python -m src.analysis.acuerdo_gold --usuarios usuarios_A1_A4.json --entregas CARPETA --gold-privado gold/privado --paquetes gold/paquetes --salida SALIDA [--politica por_eje] [--replicas 2000]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

from .. import guard
from ..agreement.acuerdo import alpha_krippendorff_masi, kappa_cohen_por_pareja, kappa_fleiss, normalizar_destinatarios
from ..importacion.inception_xmi import (CONFIG_APROBADA, ESTADO_TERMINADO, ImportacionInvalida, _estados_del_proyecto, _leer_cas, _localizar, _tipo_por_sufijo, _uno, cargar_manifest)
from . import consistencia_piloto as cp
from .control_gold import _zip_de
from .recepcion_piloto import CODIGOS, _extraer

PROPOSITO = "gold_acuerdo"
POLITICAS = ("por_eje", "unidad_completa")
SOLO_TIPO = {"R6", "R8"}                  # con `por_eje`: el es_obligacion cuenta y solo se excluye del eje tipo
CLASE_A = {"R4", "R5", "R7"}              # se resuelven solas; no excluyen nada
SEMILLA_IC = 20261113


class AcuerdoInvalido(RuntimeError):
    pass


# ---------------------------------------------------------------- lectura
def leer_export(zip_ruta: Path, usuario: str, nombre_a_frag: dict[str, str], texto_de) -> dict[str, dict]:
    """{frag_id: {"es": 'si'|'no'|None, "tipos": 'a+b'|None, "dest": frozenset, "pares": frozenset de (tipo, destinatario) con tipo, "reglas": [..]}} de los documentos FINISHED del usuario. `texto_de(nombre) -> str` da el texto del documento del
    paquete (R0: el texto del CAS debe ser el original). Sin pasar por el importador (que se niega ante R6, R8 y R9)."""
    cfg = CONFIG_APROBADA
    out: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _extraer(zip_ruta, tmp)
        man = tmp / "m.csv"
        with man.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frag_id", "nombre_documento"])
            w.writerows((fr, n) for n, fr in nombre_a_frag.items())
        manifest = cargar_manifest(man)
        estados = _estados_del_proyecto(tmp)
        for doc, user, ruta in _localizar(tmp):
            if doc not in manifest or (estados is not None and estados.get((doc, user)) != ESTADO_TERMINADO):
                continue
            frag = manifest[doc]["frag_id"]
            cas = _leer_cas(ruta, None)
            if cas.sofa_string != texto_de(doc):
                out[frag] = {"es": None, "tipos": None, "dest": frozenset(), "pares": frozenset(), "reglas": ["R0"]}
                continue
            ts = cas.typesystem
            try:
                ext = list(cas.select(_tipo_por_sufijo(ts, cfg.capa_extraccion)))
                valores = [_uno(e, cfg.f_es_obligacion) for e in ext]
                subtipo = _uno(ext[0], cfg.f_subtipo) if len(ext) == 1 else None
                pares = [(_uno(x, cfg.f_tipo), _uno(x, cfg.f_destinatario)) for x in cas.select(_tipo_por_sufijo(ts, cfg.capa_clasificacion))]
            except ImportacionInvalida:
                out[frag] = {"es": None, "tipos": None, "dest": frozenset(), "pares": frozenset(), "reglas": ["R3"]}
                continue
            reglas = cp.evaluar(valores, subtipo, pares)
            es = valores[0] if len(valores) == 1 and valores[0] in ("si", "no") else None
            tipos = {t for t, d in pares if t}
            out[frag] = {"es": es, "tipos": "+".join(sorted(tipos)) if tipos else None, "dest": frozenset(d for t, d in pares if t), "pares": frozenset((t, d) for t, d in pares if t), "reglas": reglas}
    return out


def diagnosticar_export(zip_ruta: Path, nombre_a_frag: dict[str, str]) -> dict:
    """Diagnóstico ESTRUCTURAL de un export (solo conteos, nunca etiquetas ni texto): documentos localizados, cuántos son del lote, usuarios distintos (sin el excluido) y estados de los documentos del lote."""
    from collections import Counter as _C
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _extraer(zip_ruta, tmp)
        estados = _estados_del_proyecto(tmp)
        locs = _localizar(tmp)
        del_lote = [(d, u) for d, u, _ in locs if d in nombre_a_frag]
        return {"anotaciones_localizadas": len(locs), "documentos_localizados": len({d for d, _, _ in locs}), "documentos_del_lote": len({d for d, _ in del_lote}), "usuarios_distintos": len({u for _, u, _ in locs}),
                "estados_de_las_anotaciones_del_lote": "sin exportedproject.json (no hay estados)" if estados is None else dict(sorted(_C(str(estados.get(k)) for k in del_lote).items()))}


def efectivas(rec: dict | None, politica: str) -> tuple[str | None, str | None, frozenset | None]:
    """(es_obligacion, tipo, destinatarios) que cuentan para el acuerdo según la política; None = no comparable. Sin registro (no anotado o no FINISHED): todo None."""
    if rec is None:
        return None, None, None
    b = {r for r in rec["reglas"] if r not in CLASE_A}
    if b and politica == "unidad_completa":
        return None, None, None
    es, tipo, dest = rec["es"], rec["tipos"], rec["dest"]
    if b - SOLO_TIPO:                     # R9, R0, R1, R2, R3: ambos ejes
        return None, None, None
    if b & SOLO_TIPO or es != "si":       # R6/R8: es cuenta, tipo no; con «no» no hay tipo
        tipo, dest = None, None
    return es, tipo, dest


# ---------------------------------------------------------------- análisis
def _fleiss(datos: dict) -> float:
    return kappa_fleiss(datos, estricto=False)["kappa"] if datos else float("nan")


def _ic_documentos(datos: dict, doc_de: dict[str, str], replicas: int, semilla: int) -> list[float] | None:
    """IC 95 % bootstrap por DOCUMENTO (se remuestrean documentos enteros, con todos sus fragmentos) del κ de Fleiss de `datos` ({frag: {anotador: valor}})."""
    por_doc: dict[str, list[str]] = {}
    for f in datos:
        por_doc.setdefault(doc_de[f], []).append(f)
    docs = sorted(por_doc)
    if len(docs) < 2:
        return None
    rng = random.Random(semilla)
    ks = []
    for _ in range(replicas):
        muestra = [rng.choice(docs) for _ in docs]
        d = {}
        for i, doc in enumerate(muestra):
            for f in por_doc[doc]:
                d[(i, f)] = datos[f]
        ks.append(_fleiss(d))
    return None if all(math.isnan(k) for k in ks) else [round(float(x), 3) for x in np.nanpercentile(ks, [2.5, 97.5])]


def _acuerdo_observado(datos: dict) -> float | None:
    """Acuerdo observado (descriptivo) sobre las anotaciones originales: proporción de fragmentos en los que las anotaciones comparables coinciden. No es un κ y no cambia ninguno."""
    return _r(sum(1 for v in datos.values() if len(set(v.values())) == 1) / len(datos)) if datos else None


def _r(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 3)


def _fila_pareja(tabla, a: str, b: str):
    """Fila de la pareja en la tabla de `kappa_cohen_por_pareja`, o None si no hay unidades comparables (la tabla ni siquiera trae a la pareja): con n = 0 el κ no se calcula."""
    if tabla is None:
        return None
    f = tabla[(tabla.anotador_1 == a) & (tabla.anotador_2 == b)]
    return f.iloc[0] if len(f) and f.iloc[0].n_compartidas > 0 else None


def analizar(registros: dict[str, dict[str, dict]], filas: list[dict], politica: str = "por_eje", replicas: int = 2000, semilla: int = SEMILLA_IC) -> tuple[dict, list[dict]]:
    """(informe con solo conteos y cifras, lista de adjudicación [{frag_id, nombre_opaco, lote, pareja, adjudica, ejes}]). `registros`: {código: {frag_id: registro de leer_export}}."""
    if politica not in POLITICAS:
        raise AcuerdoInvalido(f"política desconocida: {politica}")
    es_d, tipo_d, dest_d = {}, {}, {}
    doc_de = {f["frag_id"]: f["doc_id"] for f in filas}
    sin_anotar = {c: 0 for c in CODIGOS}
    excl = {c: {"es": 0, "tipo": 0} for c in CODIGOS}
    lista, ejes_cont = [], {"es_obligacion": 0, "tipo": 0, "destinatario": 0, "sin_valor_comparable": 0}
    for f in filas:
        fid = f["frag_id"]
        a, b = f["pareja"].split("-")
        ef = {}
        for c in (a, b):
            rec = registros.get(c, {}).get(fid)
            if rec is None:
                sin_anotar[c] += 1
            ef[c] = efectivas(rec, politica)
            if rec is not None:
                excl[c]["es"] += ef[c][0] is None
                excl[c]["tipo"] += ef[c][0] == "si" and ef[c][1] is None
        (ea, ta, da), (eb, tb, db) = ef[a], ef[b]
        ejes = []
        if ea is not None and eb is not None:
            es_d[fid] = {a: ea, b: eb}
            if ea != eb:
                ejes.append("es_obligacion")
            elif ea == "si":
                if ta is not None and tb is not None:
                    tipo_d[fid] = {a: ta, b: tb}
                    if ta != tb:
                        ejes.append("tipo")
                    else:
                        da, db = normalizar_destinatarios(da), normalizar_destinatarios(db)       # el destinatario vacío (None) es una categoría más, como en el acuerdo del piloto
                        dest_d[fid] = {a: da, b: db}
                        if da != db:
                            ejes.append("destinatario")
                else:
                    ejes.append("sin_valor_comparable")      # un eje (tipo) no comparable por una exclusión
        else:
            ejes.append("sin_valor_comparable")
        for e in ejes:
            ejes_cont[e] += 1
        if ejes:
            lista.append({"frag_id": fid, "nombre_opaco": f["nombre_opaco"], "lote": f["lote"], "pareja": f["pareja"], "adjudica": f["adjudica"], "ejes": "+".join(ejes)})
    por_pareja = {}
    ces = kappa_cohen_por_pareja(es_d, ["si", "no"]) if es_d else None
    cti = kappa_cohen_por_pareja(tipo_d) if tipo_d else None
    for p in sorted({f["pareja"] for f in filas}):
        a, b = p.split("-")
        fila_es = _fila_pareja(ces, a, b)
        fila_ti = _fila_pareja(cti, a, b)
        por_pareja[p] = {"fragmentos": sum(1 for f in filas if f["pareja"] == p),
                         "es_obligacion": {"n": int(fila_es.n_compartidas) if fila_es is not None else 0, "kappa": _r(fila_es.kappa) if fila_es is not None else None, "acuerdo_observado": _r(fila_es.po) if fila_es is not None else None},
                         "tipo": {"n": int(fila_ti.n_compartidas) if fila_ti is not None else 0, "kappa": _r(fila_ti.kappa) if fila_ti is not None else None,
                                  "acuerdo_observado": _r(fila_ti.po) if fila_ti is not None else None}}
    alfa = alpha_krippendorff_masi({f: {a: set(v) for a, v in d.items()} for f, d in dest_d.items()}) if len(dest_d) >= 2 else None
    por_adj = {c: sum(1 for x in lista if x["adjudica"] == c) for c in CODIGOS}
    informe = {"politica": politica, "replicas_bootstrap": replicas, "semilla_ic": semilla, "fragmentos_del_gold": len(filas),
               "sin_registro_por_anotador": sin_anotar, "excluidos_por_anotador": excl, "por_pareja": por_pareja,
               "agrupado": {"es_obligacion": {"n": len(es_d), "kappa_fleiss": _r(_fleiss(es_d)), "ic95_por_documento": _ic_documentos(es_d, doc_de, replicas, semilla), "acuerdo_observado": _acuerdo_observado(es_d)},
                            "tipo": {"n": len(tipo_d), "kappa_fleiss": _r(_fleiss(tipo_d)), "ic95_por_documento": _ic_documentos(tipo_d, doc_de, replicas, semilla), "acuerdo_observado": _acuerdo_observado(tipo_d)},
                            "destinatario": {"n": len(dest_d), "alpha_masi": _r(alfa["alpha"]) if alfa and "alpha" in alfa else None}},
               "adjudicacion": {"fragmentos": len(lista), "por_adjudicador": por_adj, "por_eje": ejes_cont}}
    return informe, lista


# ---------------------------------------------------------------- línea de comandos
def escribir(salida: Path, informe: dict, lista: list[dict]) -> None:
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "acuerdo_gold.json").write_text(json.dumps(informe, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(salida / "adjudicacion_gold.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["frag_id", "nombre_opaco", "lote", "pareja", "adjudica", "ejes"])
        w.writeheader()
        w.writerows(sorted(lista, key=lambda x: (x["adjudica"], x["lote"], x["nombre_opaco"])))
    for c in CODIGOS:
        nombres = sorted(x["nombre_opaco"] for x in lista if x["adjudica"] == c)
        (salida / f"adjudicacion_lista_{c}.txt").write_text("\n".join(nombres) + ("\n" if nombres else ""), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--usuarios", type=Path, required=True)
    ap.add_argument("--entregas", type=Path, required=True)
    ap.add_argument("--gold-privado", type=Path, required=True)
    ap.add_argument("--paquetes", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True, help="carpeta FUERA del repositorio")
    ap.add_argument("--politica", choices=POLITICAS, default="por_eje")
    ap.add_argument("--replicas", type=int, default=2000)
    ap.add_argument("--derivados", type=Path)
    ap.add_argument("--registro-accesos", type=Path)
    a = ap.parse_args(argv)
    if a.registro_accesos:
        guard.RUTA_LOG = a.registro_accesos
    usuarios = json.loads(a.usuarios.read_text(encoding="utf-8"))
    if sorted(usuarios) != sorted(CODIGOS):
        ap.error("el mapa debe tener los cuatro códigos")
    guard.autorizar_test("gold: acuerdo por parejas rotativas y lista de adjudicación (conteos; sin etiquetas ni texto en pantalla)", PROPOSITO)
    filas = list(csv.DictReader(open(a.gold_privado / "manifest_gold.csv", encoding="utf-8-sig", newline="")))
    n2f = {f["nombre_opaco"]: f["frag_id"] for f in filas}
    registros: dict[str, dict] = {}
    for c in CODIGOS:
        ruta, _ = _zip_de(a.entregas, usuarios[c], c, a.derivados or (a.entregas.parent / "derivados"))
        if ruta is None:
            raise AcuerdoInvalido(f"falta el export de {c}")
        docs = a.paquetes / f"paquete_gold_{usuarios[c]}" / "documentos"
        registros[c] = leer_export(ruta, usuarios[c], n2f, lambda n, d=docs: (d / n).read_text(encoding="utf-8"))
    informe, lista = analizar(registros, filas, a.politica, a.replicas)
    escribir(a.salida, informe, lista)
    print(json.dumps(informe, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AcuerdoInvalido as e:
        print("ACUERDO NO CALCULADO:", e, file=sys.stderr)
        sys.exit(2)
