"""Selección de brazos en VALIDATION DENTRO de cada familia (mejor E y mejor R), fijada con su huella ANTES de abrir el test.

Enmienda de la investigadora (2026-11-17, previa a abrir el test; desviación declarada del diseño original, plan §4):
  - La selección se hace DENTRO de cada familia, no entre familias: mejor E entre E-beto y E-robertalex; mejor R entre R-gpt y R-claude. No hay «mejor Z» porque ningún contraste lo necesita.
  - NO se selecciona un «mejor modelo» global: con etiquetas débiles, la comparación entre familias favorece a los codificadores por circularidad. Tampoco se fija en validation el modelo del prototipo (OE6):
    se elegirá después de la evaluación sobre el gold, como decisión de producto y no como contraste de hipótesis.
  - `MEJOR_vs_B2` se reemplaza por dos contrastes, mejor E frente a B2 y mejor R frente a B2 (`completo`), dentro de la familia de Holm.

Reglas YA registradas en `docs/decisiones/plan_analisis_estadistico.md`, aplicadas tal cual DENTRO de cada familia:
  - §4.1–4.3: mejor en extracción (F1 de `es_obligacion`) y en clasificación (F1 macro de `tipo`); EMPATE = diferencia no significativa (McNemar exacto con Holm) y entre las empatadas decide el costo por fragmento
    (`comparacion.mejor_en`). Para los contrastes frente a B2 (criterio `completo`, que combina extracción y tipo) el «mejor E» y el «mejor R» se eligen con la regla del §4.2 (mayor F1 macro de tipo entre los que no son
    significativamente peores en extracción, McNemar exacto con Holm), aplicada dentro de la familia; es la regla registrada para elegir «el mejor» y no se inventó otra.
  - §4.6: cada brazo E se representa con la SEMILLA 42; la media ± desviación de las 3 semillas es DESCRIPTIVA y no entra a ninguna elección.
  - La configuración de cada brazo LLM es la de `configs/banco/v1/parametros.yaml`, tal cual (las corridas de validation de `data/banco/v1`).
  - Cifra principal de desarrollo: validation SIN copias de train (la submuestra de 100 fragmentos de los LLM ya es sin copias). Referencia: etiquetas DÉBILES (heurística traducida al esquema aprobado), circularidad declarada.

Parámetros declarados y APROBADOS por la investigadora (2026-11-17): `CANDIDATOS` (E-beto, E-robertalex, R-gpt y R-claude; los Z se corren pero no se seleccionan; fuera de la selección: F, descriptivo y con 30 fragmentos,
B1, que coincide por construcción con la referencia débil, y B2, el comparador); conjunto de comparación = los 100 fragmentos de validation de los LLM, los mismos para todos; costo por fragmento: LLM = USD medidos por
el banco, E = 0 USD de API; `DESEMPATE`: a igual costo se prefiere RoBERTalex sobre BETO por la nota de licencias ya registrada (sin esto el código desempataría por orden alfabético).
Se corre UNA vez: se niega si `seleccion.json` ya existe. `seleccion.json` solo trae la selección (su SHA-256 es el que fija la orden de la puerta 3); el detalle va en `seleccion_informe.json`.

Uso:  python -m src.evaluacion.seleccion_validation --banco data/banco/v1 --encoders data/encoders/validation_v1 --salida SALIDA
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from ..eval import comparacion as cmp
from ..eval.metricas_aprobado import SIN_PREDICCION
from .evaluacion_final import _f1s

FAMILIAS = {"E": ("E-beto", "E-robertalex"), "R": ("R-gpt", "R-claude")}
CANDIDATOS = FAMILIAS["E"] + FAMILIAS["R"]
CORRIDOS_SIN_SELECCION = ("Z-gpt", "Z-claude")
EXCLUIDOS = {"F-gpt": "descriptivo según el diseño y con solo 30 fragmentos en validation", "F-claude": "descriptivo según el diseño y con solo 30 fragmentos en validation",
             "B1": "coincide por construcción con la referencia débil (circular)", "B2": "es el comparador de los contrastes frente a B2, no un candidato",
             "Z-gpt": "ningún contraste necesita un «mejor Z»", "Z-claude": "ningún contraste necesita un «mejor Z»"}
DESEMPATE = ("E-robertalex", "E-beto")
SEMILLA_REPRESENTANTE = 42
LLM = {"gpt": "gpt-5.5", "claude": "claude-opus-5"}
ROTULO = "contra etiquetas débiles, preliminar (referencia = heurística traducida al esquema aprobado; no es desempeño real)"
NO_SELECCIONADO = ["mejor_modelo global (la comparación entre familias favorece a los codificadores por circularidad con etiquetas débiles)",
                   "modelo del prototipo OE6 (se elegirá después de la evaluación sobre el gold, como decisión de producto y no como contraste de hipótesis)"]


class SeleccionInvalida(RuntimeError):
    pass


def sha256_archivo(ruta: Path) -> str:
    return hashlib.sha256(Path(ruta).read_bytes()).hexdigest()


def _jsonl(ruta: Path) -> list[dict]:
    return [json.loads(l) for l in Path(ruta).read_text(encoding="utf-8").splitlines() if l.strip()]


def leer_llm(banco: Path) -> tuple[dict, dict, dict]:
    """({brazo: {frag_id: decisión | SIN_PREDICCION}}, {brazo: USD por fragmento}, {brazo: huellas}) de las corridas Z y R de validation."""
    pred, costo, huellas = {}, {}, {}
    for corto, modelo in LLM.items():
        for brazo in ("Z", "R"):
            base = Path(banco) / f"{modelo}_{brazo}"
            filas = _jsonl(base / "predicciones.jsonl")
            gasto = _jsonl(base / "gasto.jsonl")
            pred[f"{brazo}-{corto}"] = {r["frag_id"]: r["prediccion"] for r in filas}
            costo[f"{brazo}-{corto}"] = sum(x["costo_usd"] for x in gasto) / len(filas)
            huellas[f"{brazo}-{corto}"] = {"predicciones.jsonl": sha256_archivo(base / "predicciones.jsonl"), "gasto.jsonl": sha256_archivo(base / "gasto.jsonl")}
    return pred, costo, huellas


def leer_encoder(encoders: Path, modelo: str, semilla: int) -> dict:
    return {r["frag_id"]: r["prediccion"] for r in _jsonl(Path(encoders) / f"{modelo}_s{semilla}.jsonl")}


def _referencia_debil(ids: list[str]) -> tuple[dict, dict]:
    from ..banco.muestra import muestra_validacion, referencia_debil
    m = muestra_validacion().set_index("frag_id")
    faltan = [i for i in ids if i not in m.index]
    if faltan:
        raise SeleccionInvalida(f"{len(faltan)} fragmentos de las corridas no están en la submuestra de validation")
    return {i: referencia_debil(m.loc[i, "heur_modal"]) for i in ids}, {i: str(m.loc[i, "doc_id"]) for i in ids}


def seleccionar(gold: dict, docs: dict, pred: dict, costo: dict, familias=FAMILIAS, desempate=DESEMPATE, n_boot: int = 500, semilla: int = 42) -> tuple[dict, dict]:
    """(selección, detalle). Función pura: aplica las reglas registradas DENTRO de cada familia, solo sobre sus candidatos; cualquier otro brazo que venga en `pred` se ignora.
    Claves de la selección: `mejor_<F>_tipo`, `mejor_<F>_extraccion` (empate por McNemar con Holm y costo) y `mejor_<F>_B2` (regla del §4.2 dentro de la familia) para cada familia F; sin `mejor_modelo`."""
    ids = sorted(gold)
    g, grupos = [gold[i] for i in ids], [docs[i] for i in ids]
    sel, detalle = {}, {"familias": {}}
    for fam, miembros in familias.items():
        presentes = [b for b in miembros if b in pred]
        if not presentes:
            raise SeleccionInvalida(f"la familia {fam} no tiene candidatos")
        P = {b: [pred[b].get(i, SIN_PREDICCION) for i in ids] for b in presentes}
        f1e, f1t = {}, {}
        for b in P:
            f1e[b], f1t[b] = _f1s(g, P[b], grupos, n_boot, semilla)
        f1t = {b: v for b, v in f1t.items() if v == v}
        c = {b: costo[b] for b in P if b in costo}
        sel[f"mejor_{fam}_extraccion"] = cmp.mejor_en(f1e, c, gold=g, predicciones=P, criterio="extraccion", desempate=desempate)
        sel[f"mejor_{fam}_tipo"] = cmp.mejor_en(f1t, c, gold=g, predicciones=P, criterio="tipo", desempate=desempate)
        peores, tabla = cmp.significativamente_peores_en_extraccion(g, P, f1e, costo=c)
        sel[f"mejor_{fam}_B2"] = cmp.elegir_prototipo(f1e, f1t, peores, c, gold=g, predicciones=P, desempate=desempate)
        detalle["familias"][fam] = {"candidatos": presentes, "f1_es_obligacion": f1e, "f1_macro_tipo": f1t, "significativamente_peores_en_extraccion": sorted(peores),
                                    "tabla_peores": tabla.to_dict("records") if len(tabla) else []}
    return {k: sel[k] for k in sorted(sel)}, detalle


def correr(banco: Path, encoders: Path, salida: Path, referencia: tuple[dict, dict] | None = None, n_boot: int = 500) -> dict:
    salida = Path(salida)
    if (salida / "seleccion.json").exists():
        raise SeleccionInvalida("ya existe seleccion.json: la selección se fija una sola vez")
    pred, costo, huellas = leer_llm(banco)
    ids = set(pred["Z-gpt"])
    if any(set(p) != ids for p in pred.values()):
        raise SeleccionInvalida("los brazos LLM no se corrieron sobre los mismos fragmentos de validation")
    for modelo in ("beto", "robertalex"):
        e = leer_encoder(encoders, modelo, SEMILLA_REPRESENTANTE)
        if not ids <= set(e):
            raise SeleccionInvalida(f"{modelo}_s42 no tiene predicciones para todos los fragmentos de la submuestra de validation")
        pred[f"E-{modelo}"] = {i: e[i] for i in ids}
        costo[f"E-{modelo}"] = 0.0
    gold, docs = referencia if referencia is not None else _referencia_debil(sorted(ids))
    if set(gold) != ids:
        raise SeleccionInvalida("la referencia no cubre exactamente los fragmentos de la submuestra")
    sel, det = seleccionar(gold, docs, pred, costo, n_boot=n_boot)
    desc = {}                                                    # descriptivo: media ± desviación de las 3 semillas de cada E (no entra a ninguna elección)
    g_ids = sorted(ids)
    g, grupos = [gold[i] for i in g_ids], [docs[i] for i in g_ids]
    for modelo in ("beto", "robertalex"):
        vals = []
        for s in (42, 43, 44):
            e = leer_encoder(encoders, modelo, s)
            vals.append(_f1s(g, [e.get(i, SIN_PREDICCION) for i in g_ids], grupos, n_boot, 42))
        a = np.array(vals, dtype=float)
        desc[f"E-{modelo}"] = {"semillas": [42, 43, 44], "f1_es_obligacion_media": float(np.nanmean(a[:, 0])), "f1_es_obligacion_desviacion": float(np.nanstd(a[:, 0], ddof=1)),
                               "f1_macro_tipo_media": float(np.nanmean(a[:, 1])), "f1_macro_tipo_desviacion": float(np.nanstd(a[:, 1], ddof=1)), "nota": "descriptivo; con n = 3 la desviación es poco fiable"}
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "seleccion.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    huella = sha256_archivo(salida / "seleccion.json")
    assert re.fullmatch(r"[0-9a-f]{64}", huella)
    informe = {"rotulo": ROTULO, "n_fragmentos": len(ids), "n_documentos": len(set(docs.values())), "familias": {k: list(v) for k, v in FAMILIAS.items()}, "excluidos_de_la_seleccion": EXCLUIDOS,
               "no_se_selecciona": NO_SELECCIONADO, "desempate_a_igual_costo": list(DESEMPATE), "costo_usd_por_fragmento": {k: round(v, 5) for k, v in costo.items()}, "detalle": det,
               "encoders_descriptivo_3_semillas": desc, "semilla_representante_de_los_E": SEMILLA_REPRESENTANTE, "seleccion": sel, "seleccion_sha256": huella,
               "entradas": {"llm": huellas, "encoders": {f"{m}_s{s}": sha256_archivo(Path(encoders) / f"{m}_s{s}.jsonl") for m in ("beto", "robertalex") for s in (42, 43, 44)}}}
    (salida / "seleccion_informe.json").write_text(json.dumps(informe, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    (salida / "SELECCION_HUELLA.txt").write_text(f"{huella}  seleccion.json\n", encoding="utf-8")
    return informe


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--encoders", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        inf = correr(a.banco, a.encoders, a.salida)
    except (SeleccionInvalida, FileNotFoundError, ValueError) as e:
        print("SELECCIÓN NO FIJADA:", e, file=sys.stderr)
        return 2
    print(json.dumps({"seleccion": inf["seleccion"], "seleccion_sha256": inf["seleccion_sha256"], "rotulo": inf["rotulo"]}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
