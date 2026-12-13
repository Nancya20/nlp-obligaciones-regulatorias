"""Evaluación final (puerta 3): UN comando que, con el gold final congelado, las predicciones de los brazos y la selección fijada en validation, calcula todo lo que va al paper.

Conjuntos de evaluación (decisión de la investigadora, 2026-11-17, antes de abrir el test):
  - PRINCIPAL (H1–H3, McNemar exacto bilateral con Holm): los 134 fragmentos del gold, con la etiqueta final por mayoría de tres por eje (pareja v2.2/v2.2.1 + adjudicador v2.3).
  - Los 62 del PILOTO NO entran en la principal (se anotaron con la v2.1, antes de la calibración); si se reportan, van APARTE y de forma descriptiva.
  - Subconjunto POSTERIOR AL CORTE (31 fragmentos, su propio gold): SEPARADO y descriptivo; nunca se suma a la principal.
  Los conjuntos aparte se evalúan con su propio gold y sus propias predicciones (mismos brazos); no tienen contrastes, solo ejes con IC por documento.

Qué calcula (sin decidir nada nuevo: usa los módulos aprobados `eval.metricas_aprobado` y `eval.comparacion`):
  - por brazo (B1, B2, Z/F/R con gpt y claude, E-robertalex, E-beto): los tres ejes (`es_obligacion`, `tipo`, `destinatario`) con precisión, recall y F1 por categoría, macro y micro, soporte e IC por documento;
    la tasa de fragmentos sin predicción y el costo;
  - la familia de contrastes del plan (H1, H2, H3 y mejor frente a B2) SOLO sobre la principal. Few-shot corre sobre todos los fragmentos y sigue siendo descriptivo según el diseño.

Modos:
  --sintetico        Prueba de punta a punta con datos inventados y los brazos de API en MODO SIMULADO (`ClienteSimulado` del banco): sin red, claves ni gold, sin pasar por `guard` ni escribir en el registro de accesos.
  --real             Exige una ORDEN escrita de la investigadora (`--orden`), verifica las huellas SHA-256 del gold final, de la selección y de cada gold aparte entregado y SOLO entonces registra el acceso con `src.guard`
                     (propósito `eval_final`). Sin orden válida se niega (salida 2) ANTES de leer nada. Se corre una sola vez: si ya existe `resultados_finales.json` en la salida, se niega.
  --preparar-orden   Prepara el borrador de la orden (JSON y texto) con la frase y las huellas, para que la investigadora lo firme (nombre y fecha) después de congelar el gold. Se niega si el gold no es COMPLETO.

Entradas del modo real:
  gold_final.json (+ informe_integracion.json al lado, para preparar la orden)   lista de {"frag_id", "doc_id", "decision": {"es_obligacion", "pares": [{"tipo", "destinatario"}]}}
  predicciones/<brazo>.jsonl      una línea por fragmento: {"frag_id", "prediccion": decisión | "SIN_PREDICCION", "costo_usd"?}   (formato de `banco.corrida.exportar`)
  seleccion.json                  la selección fijada en validation, dentro de cada familia: mejor_E_tipo, mejor_R_tipo, mejor_E_extraccion, mejor_R_extraccion, mejor_E_B2, mejor_R_B2 (sin «mejor modelo» global)
  --post-corte-gold F --post-corte-predicciones DIR     (opcional) gold y predicciones del subconjunto posterior al corte
  --piloto-gold F --piloto-predicciones DIR             (opcional) idem para el piloto, descriptivo
Salidas: resultados_finales.json, resumen_brazos.csv, resumen_conjuntos_aparte.csv, contrastes.csv y MANIFEST_resultados.json (huellas SHA-256 de cada salida).
"""
from __future__ import annotations

import argparse
import subprocess
import csv
import hashlib
import json
import math
import random
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd

from .. import guard
from ..banco import cache as cache_mod
from ..banco.clientes import ClienteSimulado
from ..banco.config import cargar
from ..banco.corrida import SIN_PREDICCION, correr
from ..banco.gasto import ControlGasto
from ..eval import comparacion as cmp
from ..eval.metricas_aprobado import evaluar_ejes, evaluar_es_obligacion, evaluar_tipo, f1_binario
from . import predicciones_final as pf

FRASE_ORDEN = "AUTORIZO LA EVALUACION FINAL SOBRE TEST (PUERTA 3)"
MODELOS = {"gpt": "gpt-5.5", "claude": "claude-opus-5"}
BRAZOS = ("B1", "B2", "Z-gpt", "Z-claude", "F-gpt", "F-claude", "R-gpt", "R-claude", "E-robertalex", "E-beto")
PROPOSITO = "eval_final"
PROPOSITO_POST = "analisis_post_eval"          # análisis posteriores a la corrida: solo etiquetas, nunca texto (2026-11-21)
FRASE_ORDEN_APARTE = "AUTORIZO LA EVALUACION DESCRIPTIVA DEL SUBCONJUNTO POSTERIOR AL CORTE"
TOPE_GASTO_POR_DEFECTO = 15.0          # USD de los brazos de API en la orden (decisión de la investigadora, 2026-11-19); el banco aborta si se supera
PARQUET = pf.PARQUET
TIPOS = ("mandato", "prohibicion", "habilitacion")
DESTS = ("operador", "regulador", "usuario_final", None)
NOTAS = {"gold_experto": "Análisis de sensibilidad 2 (enmienda del 2026-11-20, registrada antes de abrir la prueba): gold con adjudicación experta; la investigadora decidió a ciegas los fragmentos no unánimes en es_obligacion, sin ver los votos de los anotadores, la etiqueta por mayoría ni ninguna predicción, y su etiqueta reemplaza a la mayoría solo en esta versión. Descriptivo y fuera de la familia de Holm; el gold principal (mayoría de tres) es el único que decide H1 a H3. Limitación declarada: la investigadora no es una anotadora independiente.",
         "sensibilidad_unanimes": "Análisis de sensibilidad (enmienda del 2026-11-20, registrada antes de abrir la prueba): los mismos brazos sobre el subconjunto de fragmentos del gold con es_obligacion unánime (3 de 3); descriptivo, subconjunto de la evaluación principal (no es un conjunto aparte), fuera de la familia de contrastes de Holm.",
         "post_corte": "Subconjunto posterior al corte: descriptivo y con potencia limitada (n pequeño); separado de la evaluación principal, nunca se suma a ella; se reporta con IC por documento. Anotado con la guía v2.3.",
         "piloto": "Piloto: anotado con la guía v2.1, antes de la calibración; no entra en la evaluación principal; solo descriptivo."}
CONJUNTOS_APARTE = ("post_corte", "piloto")


class EvaluacionNoAutorizada(RuntimeError):
    pass


RAIZ_REPO = Path(__file__).resolve().parents[2]


def estado_codigo() -> dict:
    """Commit y árboles de `src` y `tests` del repositorio desde el que se corre, y si esos dos árboles están sin cambios sin commitear. La orden fija esto: la corrida real se niega si el código que corre no es el de la orden."""
    def git(*a):
        return subprocess.run(["git", *a], cwd=RAIZ_REPO, capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "arbol_src": git("rev-parse", "HEAD:src"), "arbol_tests": git("rev-parse", "HEAD:tests"), "limpio": git("status", "--porcelain", "--", "src", "tests") == ""}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _limpio(x):
    """JSON válido: NaN e infinitos pasan a None."""
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, dict):
        return {k: _limpio(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_limpio(v) for v in x]
    if hasattr(x, "item"):
        return _limpio(x.item())
    return x


def _registros(x):
    """DataFrame -> lista de registros; un diccionario (como el del destinatario) se convierte campo a campo."""
    if x is None:
        return None
    if isinstance(x, pd.DataFrame):
        return _limpio(x.to_dict("records"))
    if isinstance(x, dict):
        return {k: _registros(v) for k, v in x.items()}
    return _limpio(x)


# ------------------------------------------------------------------ núcleo (función pura; no abre nada protegido)
def _f1s(gold: list, pred: list, grupos: list, n_boot: int, semilla: int) -> tuple[float, float]:
    es = evaluar_es_obligacion(gold, pred, grupos, n_boot=n_boot, semilla=semilla)
    f1_ext = f1_binario(es)["f1"]
    try:
        t = evaluar_tipo(gold, pred, grupos, n_boot=n_boot, semilla=semilla)
        f1_tipo = float(t[t["clase"] == "macro-F1"]["f1"].iloc[0])
    except ValueError:
        f1_tipo = float("nan")
    return float(f1_ext), f1_tipo


def _por_brazo(gold: list, pred: list, grupos: list, costo: float, n_boot: int, semilla: int) -> dict:
    ejes = evaluar_ejes(gold, pred, grupos, n_boot=n_boot, semilla=semilla)
    r = {"es_obligacion": _registros(ejes["es_obligacion"]), "tipo": _registros(ejes["tipo"]), "destinatario": _registros(ejes["destinatario"]),
         "sin_prediccion": _limpio(ejes["sin_prediccion"]), "costo_usd": round(float(costo), 4)}
    r["f1_es_obligacion"], r["f1_macro_tipo"] = _f1s(gold, pred, grupos, n_boot, semilla)
    return r


def _evaluar_conjunto(gold: dict, docs: dict, predicciones: dict, costos: dict, n_boot: int, semilla: int):
    ids = sorted(gold)
    g, grupos = [gold[i] for i in ids], [docs[i] for i in ids]
    P = {b: [p.get(i, SIN_PREDICCION) for i in ids] for b, p in predicciones.items()}
    res = {"n_fragmentos": len(ids), "n_documentos": len(set(grupos)), "brazos": {b: _por_brazo(g, P[b], grupos, costos.get(b, 0.0), n_boot, semilla) for b in P}}
    return res, g, P


def evaluar(gold: dict, docs: dict, predicciones: dict, seleccion: dict, costos: dict | None = None, aparte: dict | None = None, *, n_boot: int = 2000, semilla: int = 42,
            unanimes: list | set | None = None, gold_experto: dict | None = None) -> dict:
    """`gold`: {frag_id: decisión} de la evaluación PRINCIPAL; `docs`: {frag_id: doc_id}; `predicciones`: {brazo: {frag_id: decisión | SIN_PREDICCION}}; `seleccion`: mejores brazos fijados en validation.
    `aparte`: {nombre: {"gold", "docs", "predicciones"}} para los conjuntos separados (`post_corte`, `piloto`), evaluados con su propio gold, solo descriptivos y nunca sumados a la principal.
    Un fragmento sin predicción cuenta como error (nunca se excluye). Devuelve un diccionario serializable."""
    costos = costos or {}
    out, g, P = _evaluar_conjunto(gold, docs, predicciones, costos, n_boot, semilla)
    out["seleccion"] = seleccion
    contrastes, omitidos = cmp.familia_de_contrastes(list(P), seleccion)
    out["contrastes"] = _registros(cmp.comparar_familia(g, P, contrastes)) or []
    out["contrastes_omitidos"] = omitidos
    out["conjuntos_aparte"] = {}
    for nombre, c in (aparte or {}).items():
        if nombre not in CONJUNTOS_APARTE:
            raise ValueError(f"conjunto aparte desconocido: {nombre}")
        if set(c["gold"]) & set(gold):
            raise ValueError(f"el conjunto aparte {nombre} comparte fragmentos con la evaluación principal")
        res, _, _ = _evaluar_conjunto(c["gold"], c["docs"], c["predicciones"], {}, n_boot, semilla)
        res["nota"] = NOTAS[nombre]
        out["conjuntos_aparte"][nombre] = res
    if unanimes is not None:                                              # análisis de sensibilidad: mismos brazos, subconjunto unánime de la principal; descriptivo y sin contrastes (fuera de Holm)
        ids = sorted(set(unanimes))
        if not ids or not set(ids) <= set(gold):
            raise ValueError("el subconjunto unánime debe ser no vacío y estar contenido en el gold de la evaluación principal")
        res, _, _ = _evaluar_conjunto({i: gold[i] for i in ids}, {i: docs[i] for i in ids}, predicciones, {}, n_boot, semilla)
        res.update({"nota": NOTAS["sensibilidad_unanimes"], "descriptivo": True, "fuera_de_holm": True, "subconjunto_de": "principal"})
        out["conjuntos_aparte"]["sensibilidad_unanimes"] = res
    if gold_experto is not None:                                          # análisis de sensibilidad 2: mismos brazos y mismos fragmentos, con la etiqueta experta en los no unánimes; descriptivo y fuera de Holm
        if set(gold_experto) != set(gold):
            raise ValueError("el gold experto debe tener exactamente los mismos fragmentos que el gold principal")
        res, _, _ = _evaluar_conjunto(gold_experto, docs, predicciones, {}, n_boot, semilla)
        res.update({"nota": NOTAS["gold_experto"], "descriptivo": True, "fuera_de_holm": True, "version_del_gold": "adjudicación experta en los fragmentos no unánimes; el resto, igual que el principal"})
        out["conjuntos_aparte"]["gold_experto"] = res
    return out


def resumen_csv(res: dict) -> pd.DataFrame:
    filas = []
    for b, r in res["brazos"].items():
        sp = r["sin_prediccion"] or {}
        filas.append({"brazo": b, "f1_es_obligacion": r["f1_es_obligacion"], "f1_macro_tipo": r["f1_macro_tipo"], "tasa_sin_prediccion": sp.get("tasa_sin_prediccion"), "costo_usd": r["costo_usd"]})
    return pd.DataFrame(filas)


def resumen_aparte_csv(res: dict) -> pd.DataFrame:
    filas = []
    for nombre, c in res["conjuntos_aparte"].items():
        for b, r in c["brazos"].items():
            sp = r["sin_prediccion"] or {}
            filas.append({"conjunto": nombre, "n_fragmentos": c["n_fragmentos"], "brazo": b, "f1_es_obligacion": r["f1_es_obligacion"], "f1_macro_tipo": r["f1_macro_tipo"],
                          "tasa_sin_prediccion": sp.get("tasa_sin_prediccion")})
    return pd.DataFrame(filas, columns=["conjunto", "n_fragmentos", "brazo", "f1_es_obligacion", "f1_macro_tipo", "tasa_sin_prediccion"])


SALIDAS = ("resultados_finales.json", "resumen_brazos.csv", "resumen_conjuntos_aparte.csv", "contrastes.csv")


def escribir(res: dict, salida: Path, extra: dict | None = None) -> dict:
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    res = {**res, **(extra or {})}
    (salida / "resultados_finales.json").write_text(json.dumps(_limpio(res), ensure_ascii=False, indent=1), encoding="utf-8")
    resumen_csv(res).to_csv(salida / "resumen_brazos.csv", index=False)
    resumen_aparte_csv(res).to_csv(salida / "resumen_conjuntos_aparte.csv", index=False)
    pd.DataFrame(res["contrastes"]).to_csv(salida / "contrastes.csv", index=False)
    man = {n: sha256_bytes((salida / n).read_bytes()) for n in SALIDAS}
    for k, h in man.items():
        assert re.fullmatch(r"[0-9a-f]{64}", h), k
    (salida / "MANIFEST_resultados.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


# ------------------------------------------------------------------ modo sintético (sin red, sin claves, sin gold)
class _IndiceVacio:
    def recuperar(self, texto, doc_id, grupo=None):
        return []


def _decision(rng: random.Random) -> dict:
    if rng.random() < 0.4:
        return {"es_obligacion": "no", "pares": []}
    return {"es_obligacion": "si", "pares": [{"tipo": rng.choice(TIPOS), "destinatario": rng.choice(DESTS)} for _ in range(1 if rng.random() < 0.85 else 2)]}


def _ruido(d: dict, p: float, rng: random.Random):
    if rng.random() < 0.02:
        return SIN_PREDICCION
    if rng.random() < p:
        return _decision(rng)
    return d


def conjunto_sintetico(semilla: int, n: int, n_docs: int, cfg, trabajo: Path, prefijo: str) -> tuple[dict, dict, dict, dict]:
    """(gold, docs, predicciones por brazo, costos) con texto inventado. Los brazos B1, B2 y E se simulan como copias ruidosas del gold; los de API se corren de verdad con el cliente simulado del banco."""
    rng = random.Random(semilla)
    ids = [f"{prefijo}-d{(i % n_docs):02d}:{i:04d}" for i in range(n)]
    docs = {i: i.split(":")[0] for i in ids}
    gold = {i: _decision(rng) for i in ids}
    textos = {i: f"Texto sintético {prefijo} {k}: el sujeto {k % 7} deberá, podrá o no podrá hacer la acción número {k} en {5 + k % 20} días." for k, i in enumerate(ids)}
    pred = {"B1": {i: _ruido(gold[i], 0.45, rng) for i in ids}, "B2": {i: _ruido(gold[i], 0.30, rng) for i in ids},
            "E-robertalex": {i: _ruido(gold[i], 0.12, rng) for i in ids}, "E-beto": {i: _ruido(gold[i], 0.15, rng) for i in ids}}
    frags = pd.DataFrame({"frag_id": ids, "doc_id": [docs[i] for i in ids], "texto": [textos[i] for i in ids], "grupo": float("nan")})
    costos = {"B1": 0.0, "B2": 0.0, "E-robertalex": 0.20, "E-beto": 0.15}      # costo de referencia de los brazos sin API (equivalente de GPU; en la práctica lo fija el plan); desempata la selección
    for corto, modelo in MODELOS.items():
        for brazo in ("Z", "F", "R"):
            cache = cache_mod.CacheDisco(Path(trabajo) / f"cache_{prefijo}")
            control = ControlGasto(registro=Path(trabajo) / f"gasto_{prefijo}_{corto}_{brazo}.jsonl")
            res = correr(cfg, modelo, brazo, frags, ClienteSimulado(modelo), cache, control, indice=_IndiceVacio())
            pred[f"{brazo}-{corto}"] = {r["frag_id"]: (SIN_PREDICCION if r["prediccion"] == SIN_PREDICCION else {k: r["prediccion"][k] for k in ("es_obligacion", "pares")}) for r in res}
            costos[f"{brazo}-{corto}"] = sum(r["costo_usd"] for r in res)
    return gold, docs, pred, costos


def seleccion_en_validation(gold: dict, docs: dict, pred: dict, costos: dict, n_boot: int, semilla: int) -> dict:
    """La selección que en la práctica se fija con validation ANTES de abrir el test (aquí, con un conjunto sintético distinto): dentro de cada familia, sin «mejor modelo» global (enmienda del 2026-11-17)."""
    from .seleccion_validation import seleccionar
    sel, _ = seleccionar(gold, docs, pred, costos, n_boot=n_boot, semilla=semilla)
    return sel


def correr_sintetico(salida: Path, n: int = 134, n_docs: int = 15, n_boot: int = 200, semilla: int = 42, n_post_corte: int = 31, n_piloto: int = 62) -> dict:
    cfg = cargar("v1")
    with tempfile.TemporaryDirectory() as tmp:
        gv, dv, pv, cv = conjunto_sintetico(semilla + 1, 60, 9, cfg, Path(tmp), "val")
        seleccion = seleccion_en_validation(gv, dv, pv, cv, n_boot, semilla)
        gt, dt, pt, ct = conjunto_sintetico(semilla, n, n_docs, cfg, Path(tmp), "test")
        aparte = {}
        for nombre, nn, nd, off in (("post_corte", n_post_corte, 5, 2), ("piloto", n_piloto, 4, 3)):
            if nn:
                g_, d_, p_, _ = conjunto_sintetico(semilla + off, nn, nd, cfg, Path(tmp), nombre)
                aparte[nombre] = {"gold": g_, "docs": d_, "predicciones": p_}
        res = evaluar(gt, dt, pt, seleccion, ct, aparte, n_boot=n_boot, semilla=semilla)
    man = escribir(res, salida, {"modo": "SINTETICO: datos inventados y brazos de API simulados; no es ningún resultado del estudio"})
    return {"resultado": res, "manifest": man}


# ------------------------------------------------------------------ modo real (puerta 3) y orden
def _hash_archivo(ruta) -> str:
    return sha256_bytes(Path(ruta).read_bytes())


def preparar_orden(gold_final: Path, seleccion: Path, salida: Path, post_corte_gold: Path | None = None, piloto_gold: Path | None = None, *, modelos_dir: Path | None = None,
                   corridas: Path | None = None, tope_gasto_usd: float = TOPE_GASTO_POR_DEFECTO, config: str = "v1", post_corte_manifiesto: Path | None = None,
                   unanimes: Path | None = None, gold_experto: Path | None = None, codigo: dict | None = None) -> Path:
    """Escribe el BORRADOR de la orden (JSON y texto) para la puerta 3, con la frase y las huellas; `autorizada_por` y `fecha` quedan vacíos para que los llene la investigadora al firmar.
    Se niega si el gold final no es completo (el `informe_integracion.json` de al lado debe decir `completo`)."""
    gold_final = Path(gold_final)
    inf = gold_final.parent / "informe_integracion.json"
    if gold_final.name != "gold_final.json" or not inf.is_file() or json.loads(inf.read_text(encoding="utf-8")).get("completo") is not True:
        raise EvaluacionNoAutorizada("no se prepara una orden sobre un gold que no sea `gold_final.json` COMPLETO (con `informe_integracion.json` que lo confirme)")
    orden = {"puerta": 3, "frase": FRASE_ORDEN, "autorizada_por": "", "fecha": "", "gold_final_sha256": _hash_archivo(gold_final), "seleccion_sha256": _hash_archivo(seleccion)}
    if post_corte_gold:
        orden["post_corte_gold_sha256"] = _hash_archivo(post_corte_gold)
    if piloto_gold:
        orden["piloto_gold_sha256"] = _hash_archivo(piloto_gold)
    if unanimes:
        _ids_unanimes(unanimes, gold_final)                              # valida: no vacío y contenido en el gold
        orden["unanimes_sha256"] = _hash_archivo(unanimes)
    if gold_experto:
        _gold_experto(gold_experto, gold_final)                          # valida: mismos fragmentos que el gold principal
        orden["gold_experto_sha256"] = _hash_archivo(gold_experto)
    if modelos_dir is not None:                                         # la orden autoriza en UN solo acto las predicciones y la evaluación
        if corridas is None or not (tope_gasto_usd > 0):
            raise EvaluacionNoAutorizada("para autorizar las predicciones la orden necesita --corridas y un tope de gasto mayor que cero")
        estado = codigo if codigo is not None else estado_codigo()
        if not estado.get("limpio"):
            raise EvaluacionNoAutorizada("el código (src y tests) tiene cambios sin commitear: no se prepara la orden; se hace commit y se corre la suite antes")
        orden["codigo"] = {k: estado[k] for k in ("commit", "arbol_src", "arbol_tests")}
        orden["tope_gasto_usd"] = float(tope_gasto_usd)
        orden["solo_normas_publicas"] = True
        orden["brazos"] = json.loads(json.dumps(pf.describir_brazos(cargar(config), Path(modelos_dir), Path(corridas)), ensure_ascii=False))
        orden["conjuntos"] = _conjuntos_de_la_orden(gold_final, post_corte_manifiesto, post_corte_gold, unanimes, gold_experto)
        if post_corte_manifiesto:
            orden["post_corte_manifiesto_sha256"] = _hash_archivo(post_corte_manifiesto)
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "orden_puerta_3.json").write_text(json.dumps(orden, ensure_ascii=False, indent=1), encoding="utf-8")
    lineas = [f"- {k}: `{v}`" for k, v in orden.items() if k.endswith("_sha256")]
    if "conjuntos" in orden:
        for nombre, c in orden["conjuntos"].items():
            lineas.append(f"- conjunto {nombre}: {c['n']} fragmentos · " + " · ".join(f"{k} `{v}`" for k, v in c.items() if k.endswith("_sha256")) + (" · descriptivo" if c.get("descriptivo") else ""))
    if "codigo" in orden:
        c = orden["codigo"]
        lineas.append(f"- código que correrá: commit `{c['commit']}` · árbol src `{c['arbol_src']}` · árbol tests `{c['arbol_tests']}` (la corrida se niega si el código de `src` o `tests` no es este o tiene cambios sin commitear)")
    if "brazos" in orden:
        lineas += [f"- tope de gasto de los brazos de API: {orden['tope_gasto_usd']} USD (el banco aborta si se supera); solo normas públicas"]
        for b in orden["brazos"]:
            huella = b.get("sha256_mejor_pt") or b.get("huella_config_banco") or ", ".join(f"{k}={v}" for k, v in (b.get("huella_codigo") or {}).items())
            lineas.append(f"- brazo {b['brazo']}: {b.get('modelo') or b.get('checkpoint')} · huella `{huella}`")
    (salida / "ORDEN_PUERTA_3.md").write_text(
        "# Orden escrita para la puerta 3 (evaluación final sobre el test y el gold congelado)\n\n"
        f"Frase de autorización (debe quedar exactamente así en `orden_puerta_3.json`, campo `frase`): **{FRASE_ORDEN}**\n\n"
        "Para firmar: abrir `orden_puerta_3.json` y escribir en `autorizada_por` su nombre y en `fecha` la fecha (AAAA-MM-DD). No cambiar nada más: el comando se niega si la frase o alguna huella no coinciden.\n\n"
        "Huellas SHA-256 que la orden fija (se recalculan al correr; si el archivo cambió, no corre):\n" + "\n".join(lineas) + "\n\n"
        "Qué autoriza: abrir una sola vez el test y el gold congelado para generar las predicciones de los 10 brazos y evaluarlos con `python -m src.evaluacion.evaluacion_final --real --generar-predicciones` (un solo comando; el texto de prueba se abre solo en esa corrida); el acceso queda registrado en `reports/test_access.log` con el propósito `eval_final`. "
        "Conjuntos: principal = los 134 fragmentos del gold con la etiqueta final por mayoría de tres por eje (pareja v2.2/v2.2.1 + adjudicador v2.3); el subconjunto posterior al corte y el piloto, solo si se entregan, van aparte y descriptivos.\n", encoding="utf-8")
    return salida / "orden_puerta_3.json"


def _gold_experto(gold_experto: Path, gold_final: Path) -> dict:
    """`gold_experto.json` (versión descriptiva del gold): debe tener exactamente los mismos fragmentos que el gold final."""
    ids = {f["frag_id"] for f in json.loads(Path(gold_experto).read_text(encoding="utf-8"))}
    en_gold = {f["frag_id"] for f in json.loads(Path(gold_final).read_text(encoding="utf-8"))}
    if ids != en_gold:
        raise EvaluacionNoAutorizada("el gold experto debe tener exactamente los mismos fragmentos que el gold final")
    return {"n": len(ids)}


def _ids_unanimes(unanimes: Path, gold_final: Path) -> list[str]:
    """Los fragmentos unánimes en es_obligacion (archivo `unanimes_es_obligacion.json` de la integración); deben ser no vacíos y estar todos en el gold final."""
    ids = json.loads(Path(unanimes).read_text(encoding="utf-8")).get("frag_ids")
    en_gold = {f["frag_id"] for f in json.loads(Path(gold_final).read_text(encoding="utf-8"))}
    if not isinstance(ids, list) or not ids or not set(ids) <= en_gold:
        raise EvaluacionNoAutorizada("el subconjunto unánime debe ser no vacío y estar contenido en el gold final")
    return sorted(ids)


def _conjuntos_de_la_orden(gold_final: Path, post_corte_manifiesto: Path | None, post_corte_gold: Path | None, unanimes: Path | None = None, gold_experto: Path | None = None) -> dict:
    """Los conjuntos de la corrida con sus huellas, CALCULADAS de los archivos: la principal (gold final) y, si se entrega, el post-corte (manifiesto del lote y, si ya existe, su gold)."""
    conj = {"principal": {"n": len(json.loads(Path(gold_final).read_text(encoding="utf-8"))), "gold_sha256": _hash_archivo(gold_final)}}
    if unanimes:
        conj["sensibilidad_unanimes"] = {"n": len(_ids_unanimes(unanimes, gold_final)), "unanimes_sha256": _hash_archivo(unanimes), "descriptivo": True, "fuera_de_holm": True}
    if gold_experto:
        conj["gold_experto"] = {"n": _gold_experto(gold_experto, gold_final)["n"], "gold_experto_sha256": _hash_archivo(gold_experto), "descriptivo": True, "fuera_de_holm": True}
    if post_corte_manifiesto:
        with open(post_corte_manifiesto, encoding="utf-8-sig", newline="") as fh:
            n = sum(1 for _ in csv.DictReader(fh))
        conj["post_corte"] = {"n": n, "manifiesto_sha256": _hash_archivo(post_corte_manifiesto), "gold_sha256": _hash_archivo(post_corte_gold) if post_corte_gold else None, "descriptivo": True}
    return conj


def _leer_textos_post_corte(manifiesto: Path, paquetes: Path) -> pd.DataFrame:
    """Texto del subconjunto posterior al corte (31 fragmentos), abierto por `src.guard` (propósito `eval_final`) en la MISMA corrida; cada archivo se verifica contra el SHA-256 del manifiesto."""
    guard.autorizar_test("texto del subconjunto posterior al corte, para generar sus predicciones en la misma corrida de la puerta 3", PROPOSITO, gold=True)
    with open(manifiesto, encoding="utf-8-sig", newline="") as fh:
        filas = list(csv.DictReader(fh))
    disponibles = {}
    for d in sorted(Path(paquetes).glob("paquete_postcorte_*/documentos")):
        for f in d.glob("frag_*.txt"):
            disponibles.setdefault(f.name, f)
    out = []
    for r in filas:
        ruta = disponibles.get(r["nombre_opaco"])
        if ruta is None:
            raise EvaluacionNoAutorizada(f"falta el documento {r['nombre_opaco']} del lote posterior al corte en los paquetes")
        b = ruta.read_bytes()
        if sha256_bytes(b) != r["sha256"]:
            raise EvaluacionNoAutorizada(f"el documento {r['nombre_opaco']} no coincide con el SHA-256 del manifiesto del lote")
        out.append({"frag_id": r["frag_id"], "doc_id": r["norma"], "texto": b.decode("utf-8"), "grupo": float("nan"), "confidencial": False})
    return pd.DataFrame(out)


def _texto_vacio(x) -> bool:
    return not isinstance(x, str) or not x.strip()


def exigir_textos(textos: pd.DataFrame, nombre: str) -> None:
    """Salvaguarda general: antes de generar CUALQUIER predicción, la corrida se niega si algún texto de cualquier conjunto está vacío o es nulo (el texto de prueba salió en blanco de `fragmentos.parquet`; incidente del 2026-11-20)."""
    malos = [i for i, x in zip(textos.frag_id, textos.texto) if _texto_vacio(x)]
    if malos:
        raise EvaluacionNoAutorizada(f"el texto del conjunto «{nombre}» tiene {len(malos)} fragmento(s) vacío(s) o nulo(s): no se genera ninguna predicción")


def _leer_textos_de_test(frag_ids: list[str], parquet: Path | None = None, manifiesto: Path | None = None, paquetes: Path | None = None) -> pd.DataFrame:
    """Texto de prueba SOLO de los fragmentos del gold congelado, por `src.guard` (propósito `eval_final`), con filtro al leer: ningún otro fragmento de prueba se carga.
    Con `manifiesto` y `paquetes`, el TEXTO sale de los paquetes de los anotadores (los mismos bytes que vieron), verificado contra el SHA-256 de `manifest_gold.csv` (`fragmentos.parquet` trae el texto de test en blanco:
    `run_fase1.py:920`); del parquet solo se toman los metadatos (doc, grupo, confidencial). Una sola apertura del guardián."""
    guard.autorizar_test("texto de prueba de los fragmentos del gold congelado, para generar las predicciones de los 10 brazos (puerta 3, una sola vez)", PROPOSITO, gold=True)
    columnas = ["frag_id", "doc_id", "split", "grupo", "confidencial"] + ([] if manifiesto else ["texto"])
    f = pd.read_parquet(parquet or PARQUET, columns=columnas, filters=[("split", "==", "test"), ("frag_id", "in", list(frag_ids))])
    assert set(f.split.unique()) <= {"test"}
    if manifiesto:
        if paquetes is None:
            raise EvaluacionNoAutorizada("el texto del gold con manifiesto exige la carpeta de paquetes (--gold-paquetes)")
        with open(manifiesto, encoding="utf-8-sig", newline="") as fh:
            man = {r["frag_id"]: r for r in csv.DictReader(fh)}
        disponibles = {}
        for d in sorted(Path(paquetes).glob("paquete_gold_*/documentos")):
            for arch in d.glob("frag_*.txt"):
                disponibles.setdefault(arch.name, arch)
        textos = {}
        for fid in frag_ids:
            r = man.get(fid)
            if r is None:
                raise EvaluacionNoAutorizada(f"el fragmento {fid} no está en el manifiesto del gold")
            ruta = disponibles.get(r["nombre_opaco"])
            if ruta is None:
                raise EvaluacionNoAutorizada(f"falta el documento {r['nombre_opaco']} en los paquetes del gold")
            b = ruta.read_bytes()
            if sha256_bytes(b) != r["sha256"].strip():
                raise EvaluacionNoAutorizada(f"el documento {r['nombre_opaco']} no coincide con el SHA-256 del manifiesto del gold")
            textos[fid] = b.decode("utf-8")
        f = f.assign(texto=f.frag_id.map(textos))
    return f[["frag_id", "doc_id", "texto", "grupo", "confidencial"]].reset_index(drop=True)


def _leer_orden(ruta: Path, archivos: dict, brazos_actuales: list | None = None, conjuntos_actuales: dict | None = None) -> dict:
    try:
        o = json.loads(Path(ruta).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise EvaluacionNoAutorizada(f"no se pudo leer la orden: {e}") from e
    if o.get("puerta") != 3 or o.get("frase") != FRASE_ORDEN or not str(o.get("autorizada_por", "")).strip() or not str(o.get("fecha", "")).strip():
        raise EvaluacionNoAutorizada("la orden debe traer puerta = 3, la frase de autorización exacta, quién autoriza y la fecha")
    for clave, ruta_f in archivos.items():
        if o.get(clave) != _hash_archivo(ruta_f):
            raise EvaluacionNoAutorizada(f"la huella {clave} de la orden no coincide con el archivo entregado (o falta en la orden)")
    if brazos_actuales is not None:                                      # generar predicciones exige que la orden las haya autorizado
        tope = o.get("tope_gasto_usd")
        if not isinstance(tope, (int, float)) or isinstance(tope, bool) or tope <= 0:
            raise EvaluacionNoAutorizada("la orden no autoriza las predicciones: falta un tope de gasto mayor que cero (`tope_gasto_usd`)")
        if o.get("solo_normas_publicas") is not True:
            raise EvaluacionNoAutorizada("la orden no declara `solo_normas_publicas`: no se llama a ninguna API")
        if conjuntos_actuales is not None and o.get("conjuntos") != conjuntos_actuales:
            raise EvaluacionNoAutorizada("los conjuntos de la orden (fragmentos y huellas del gold y del manifiesto del post-corte) no coinciden con los archivos entregados")
        if json.loads(json.dumps(brazos_actuales, ensure_ascii=False)) != o.get("brazos"):
            raise EvaluacionNoAutorizada("los 10 brazos de la orden (modelo exacto y huellas de cada checkpoint) no coinciden con los que hay ahora en disco: no se predice nada")
    return o


def _leer_predicciones(carpeta: Path) -> tuple[dict, dict]:
    pred, costos = {}, {}
    for b in BRAZOS:
        p = Path(carpeta) / f"{b}.jsonl"
        if p.is_file():
            lineas = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            pred[b] = {r["frag_id"]: r["prediccion"] for r in lineas}
            costos[b] = sum(r.get("costo_usd", 0.0) for r in lineas)
    return pred, costos


def _leer_gold(ruta: Path) -> tuple[dict, dict]:
    filas = json.loads(Path(ruta).read_text(encoding="utf-8"))
    return {f["frag_id"]: f["decision"] for f in filas}, {f["frag_id"]: f["doc_id"] for f in filas}


def correr_real(gold_final: Path, predicciones: Path, seleccion: Path, orden: Path, salida: Path, post_corte_gold: Path | None = None, post_corte_predicciones: Path | None = None,
                piloto_gold: Path | None = None, piloto_predicciones: Path | None = None, n_boot: int = 2000, semilla: int = 42, generar: dict | None = None,
                unanimes: Path | None = None, gold_experto: Path | None = None, codigo: dict | None = None) -> dict:
    """`generar`: {"modelos_dir", "corridas", ...} (y, solo en pruebas, `leer_textos`, `entrenamiento_b2`, `predictor_encoders`, `fabrica_cliente`, `indice`, `cache_dir`, `simulado`).
    Con `generar`, ESTE comando produce las predicciones de los 10 brazos sobre los fragmentos del gold (abriendo el texto de prueba una sola vez, por `src.guard`) y las evalúa; `predicciones` pasa a
    ser la carpeta `<salida>/predicciones`."""
    salida = Path(salida)
    if (salida / "resultados_finales.json").exists():
        raise EvaluacionNoAutorizada("ya existe resultados_finales.json: la evaluación final se corre una sola vez")
    pc = (generar or {}).get("post_corte")                                # {"manifiesto", "paquetes", ["leer_textos"]}: el post-corte entra a la MISMA corrida
    if not generar and bool(post_corte_gold) != bool(post_corte_predicciones) or bool(piloto_gold) != bool(piloto_predicciones):
        raise EvaluacionNoAutorizada("cada conjunto aparte necesita su gold y su carpeta de predicciones")
    if generar and post_corte_gold and not pc:
        raise EvaluacionNoAutorizada("el gold del post-corte con predicciones generadas exige el manifiesto del lote (--post-corte-manifiesto) y sus paquetes")
    archivos = {"gold_final_sha256": gold_final, "seleccion_sha256": seleccion}
    if pc:
        archivos["post_corte_manifiesto_sha256"] = pc["manifiesto"]
    if post_corte_gold:
        archivos["post_corte_gold_sha256"] = post_corte_gold
    if piloto_gold:
        archivos["piloto_gold_sha256"] = piloto_gold
    if unanimes:
        archivos["unanimes_sha256"] = unanimes
    if gold_experto:
        archivos["gold_experto_sha256"] = gold_experto
    brazos_actuales = None
    if generar:
        try:
            brazos_actuales = pf.describir_brazos(cargar(generar.get("config", "v1")), Path(generar["modelos_dir"]), Path(generar["corridas"]))
        except pf.enc.IntegridadFallida as e:                            # un checkpoint cambió o no coincide con la huella registrada: no se predice nada
            raise EvaluacionNoAutorizada(f"integridad de un checkpoint: {e}") from e
    conjuntos_actuales = _conjuntos_de_la_orden(gold_final, pc["manifiesto"] if pc else None, post_corte_gold, unanimes, gold_experto) if generar else None
    o = _leer_orden(orden, archivos, brazos_actuales, conjuntos_actuales)  # se niega ANTES de abrir nada protegido y ANTES de llamar a ninguna API
    if o.get("codigo"):                                                  # el código que corre debe ser el de la orden (mismos árboles de src y tests, sin cambios sin commitear)
        actual = codigo if codigo is not None else estado_codigo()
        if not actual.get("limpio") or any(actual.get(k) != o["codigo"].get(k) for k in ("arbol_src", "arbol_tests")):
            raise EvaluacionNoAutorizada("el código (src o tests) no es el que fija la orden o tiene cambios sin commitear: no se abre nada")
    if o.get("unanimes_sha256") and not unanimes:
        raise EvaluacionNoAutorizada("la orden fija un subconjunto unánime (análisis de sensibilidad) y no se entregó: --unanimes")
    ids_unanimes = _ids_unanimes(unanimes, gold_final) if unanimes else None
    if o.get("gold_experto_sha256") and not gold_experto:
        raise EvaluacionNoAutorizada("la orden fija el gold con adjudicación experta (análisis de sensibilidad 2) y no se entregó: --gold-experto")
    gold_exp = _leer_gold(gold_experto)[0] if gold_experto else None
    if generar:
        predicciones = salida / "predicciones"
        pre_pc = salida / "predicciones_post_corte"
        for carpeta in (predicciones, pre_pc):
            if carpeta.exists() and any(carpeta.iterdir()):
                raise EvaluacionNoAutorizada("ya existen predicciones en la salida: se generan una sola vez (el texto de prueba se abre una sola vez)")
    guard.autorizar_test("evaluación final sobre el gold congelado y el test (puerta 3), una sola vez, por orden escrita de la investigadora", PROPOSITO)
    gold, docs = _leer_gold(gold_final)
    gen_informe = gen_pc = None
    if generar:
        comp: dict = {}                                                   # estado compartido entre los dos conjuntos: B2, índice y, sobre todo, el control de gasto (un solo tope)
        leer = generar.get("leer_textos") or _leer_textos_de_test
        textos = leer(sorted(gold))
        if set(textos.frag_id) != set(gold):
            raise EvaluacionNoAutorizada("el texto de prueba no cubre exactamente los fragmentos del gold")
        exigir_textos(textos, "principal")
        textos_pc = None
        if pc:                                                            # el texto del post-corte se lee y se valida ANTES de generar la primera predicción (salvaguarda general)
            textos_pc = (pc.get("leer_textos") or (lambda: _leer_textos_post_corte(pc["manifiesto"], pc["paquetes"])))()
            if len(textos_pc) != o["conjuntos"]["post_corte"]["n"]:
                raise EvaluacionNoAutorizada("el texto del post-corte no tiene los fragmentos que fija la orden")
            exigir_textos(textos_pc, "post_corte")
        try:
            gen_informe = pf.generar(textos, predicciones, cfg=cargar(generar.get("config", "v1")), modelos_dir=Path(generar["modelos_dir"]), corridas=Path(generar["corridas"]),
                                     tope_usd=float(o["tope_gasto_usd"]), entrenamiento_b2=generar.get("entrenamiento_b2"), predictor_encoders=generar.get("predictor_encoders"),
                                     fabrica_cliente=generar.get("fabrica_cliente"), indice=generar.get("indice"), cache_dir=generar.get("cache_dir"), simulado=bool(generar.get("simulado")),
                                     registro_global=generar.get("registro_global"), esperas=generar.get("esperas"), compartido=comp)
            if pc:
                gen_pc = pf.generar(textos_pc, pre_pc, cfg=cargar(generar.get("config", "v1")), modelos_dir=Path(generar["modelos_dir"]), corridas=Path(generar["corridas"]),
                                    tope_usd=float(o["tope_gasto_usd"]), entrenamiento_b2=generar.get("entrenamiento_b2"), predictor_encoders=generar.get("predictor_encoders"),
                                    fabrica_cliente=generar.get("fabrica_cliente"), indice=generar.get("indice"), cache_dir=generar.get("cache_dir"), simulado=bool(generar.get("simulado")),
                                    registro_global=generar.get("registro_global"), esperas=generar.get("esperas"), compartido=comp)
                if post_corte_gold:
                    post_corte_predicciones = pre_pc
        except pf.PrediccionesIncompletas as e:
            raise EvaluacionNoAutorizada(f"predicciones incompletas, no se evalúa: {e}") from e
    pred, costos = _leer_predicciones(predicciones)
    if not pred:
        raise EvaluacionNoAutorizada("no hay ninguna predicción en la carpeta de predicciones")
    aparte = {}
    for nombre, g_, p_ in (("post_corte", post_corte_gold, post_corte_predicciones), ("piloto", piloto_gold, piloto_predicciones)):
        if g_:
            gg, dd = _leer_gold(g_)
            pp, _ = _leer_predicciones(p_)
            aparte[nombre] = {"gold": gg, "docs": dd, "predicciones": pp}
    sel = json.loads(Path(seleccion).read_text(encoding="utf-8"))
    res = evaluar(gold, docs, pred, sel, costos, aparte, n_boot=n_boot, semilla=semilla, unanimes=ids_unanimes, gold_experto=gold_exp)
    extra = {"modo": "REAL (puerta 3)", "orden": {k: o[k] for k in ("puerta", "autorizada_por", "fecha")}, "codigo_de_la_orden": o.get("codigo"), "brazos_ausentes": [b for b in BRAZOS if b not in pred]}
    if gen_informe:
        extra["predicciones"] = {"tope_gasto_usd": o["tope_gasto_usd"], "gasto_api_usd": gen_informe["gasto_api_usd"], "tiempos_s": gen_informe["tiempos_s"], "archivos": gen_informe["verificacion"]}
    if gen_pc:
        extra["predicciones_post_corte"] = {"gasto_api_usd": gen_pc["gasto_api_usd"], "gasto_api_acumulado_de_la_corrida_usd": gen_pc["gasto_api_acumulado_de_la_corrida_usd"],
                                            "tiempos_s": gen_pc["tiempos_s"], "archivos": gen_pc["verificacion"], "evaluado_en_esta_corrida": bool(post_corte_gold),
                                            "nota": None if post_corte_gold else "predicciones guardadas; se evalúan después con su gold, sin reabrir el texto (--preparar-orden-aparte / --real-aparte)"}
    man = escribir(res, salida, extra)
    return {"resultado": res, "manifest": man}


def preparar_orden_aparte(gold: Path, predicciones: Path, salida: Path) -> Path:
    """Borrador de la orden para evaluar DESPUÉS el subconjunto posterior al corte con sus predicciones ya guardadas (sin reabrir el texto): huellas del gold y de cada archivo de predicciones."""
    pred = {b: _hash_archivo(Path(predicciones) / f"{b}.jsonl") for b in BRAZOS if (Path(predicciones) / f"{b}.jsonl").is_file()}
    if not pred:
        raise EvaluacionNoAutorizada("no hay predicciones del post-corte que evaluar")
    orden = {"conjunto": "post_corte", "frase": FRASE_ORDEN_APARTE, "autorizada_por": "", "fecha": "", "gold_sha256": _hash_archivo(gold), "predicciones_sha256": pred}
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "orden_post_corte.json").write_text(json.dumps(orden, ensure_ascii=False, indent=1), encoding="utf-8")
    return salida / "orden_post_corte.json"


def correr_aparte(gold: Path, predicciones: Path, orden: Path, salida: Path, n_boot: int = 2000, semilla: int = 42) -> dict:
    """Evalúa el post-corte con su gold y sus predicciones guardadas. Exige la orden firmada con las huellas; abre el gold por `src.guard` (propósito `analisis_post_eval`: solo etiquetas); NO abre texto."""
    salida = Path(salida)
    if (salida / "resultados_post_corte.json").exists():
        raise EvaluacionNoAutorizada("ya existe resultados_post_corte.json: se evalúa una sola vez")
    try:
        o = json.loads(Path(orden).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise EvaluacionNoAutorizada(f"no se pudo leer la orden: {e}") from e
    if o.get("conjunto") != "post_corte" or o.get("frase") != FRASE_ORDEN_APARTE or not str(o.get("autorizada_por", "")).strip() or not str(o.get("fecha", "")).strip():
        raise EvaluacionNoAutorizada("la orden del post-corte debe traer la frase exacta, quién autoriza y la fecha")
    actuales = {b: _hash_archivo(Path(predicciones) / f"{b}.jsonl") for b in BRAZOS if (Path(predicciones) / f"{b}.jsonl").is_file()}
    if o.get("gold_sha256") != _hash_archivo(gold) or o.get("predicciones_sha256") != actuales:
        raise EvaluacionNoAutorizada("las huellas de la orden no coinciden con el gold o con las predicciones entregados")
    guard.autorizar_test("evaluación descriptiva del subconjunto posterior al corte con sus predicciones ya guardadas (solo etiquetas; sin reabrir el texto)", PROPOSITO_POST, gold=True)
    g, docs = _leer_gold(gold)
    pred, costos = _leer_predicciones(predicciones)
    res, _, _ = _evaluar_conjunto(g, docs, pred, costos, n_boot, semilla)
    res = {**res, "nota": NOTAS["post_corte"], "modo": "REAL, post-corte evaluado después", "orden": {k: o[k] for k in ("conjunto", "autorizada_por", "fecha")}}
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "resultados_post_corte.json").write_text(json.dumps(_limpio(res), ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--salida", type=Path, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sintetico", action="store_true")
    g.add_argument("--real", action="store_true")
    g.add_argument("--preparar-orden", action="store_true")
    g.add_argument("--preparar-orden-aparte", action="store_true", help="orden para evaluar después el post-corte con sus predicciones ya guardadas")
    g.add_argument("--real-aparte", action="store_true", help="evalúa el post-corte con sus predicciones guardadas (no abre texto)")
    ap.add_argument("--n", type=int, default=134)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--gold-final", type=Path)
    ap.add_argument("--predicciones", type=Path)
    ap.add_argument("--seleccion", type=Path)
    ap.add_argument("--orden", type=Path)
    ap.add_argument("--post-corte-gold", type=Path)
    ap.add_argument("--post-corte-predicciones", type=Path)
    ap.add_argument("--piloto-gold", type=Path)
    ap.add_argument("--piloto-predicciones", type=Path)
    ap.add_argument("--generar-predicciones", action="store_true", help="con --real: genera las predicciones de los 10 brazos en este mismo comando (la orden debe autorizarlas)")
    ap.add_argument("--modelos-dir", type=Path, help="carpeta de los checkpoints de los codificadores (local)")
    ap.add_argument("--corridas", type=Path, help="encoders_vm_corridas_v1.json (huellas registradas de los checkpoints)")
    ap.add_argument("--parquet", type=Path, default=PARQUET)
    ap.add_argument("--gold-manifiesto", type=Path, help="manifest_gold.csv: con --generar-predicciones, el texto del gold sale de los paquetes de anotadores verificado contra su SHA-256")
    ap.add_argument("--gold-paquetes", type=Path, help="carpeta gold/paquetes con paquete_gold_<usuario>/documentos")
    ap.add_argument("--post-corte-manifiesto", type=Path, help="manifiesto del lote posterior al corte (privado): con --generar-predicciones, el post-corte entra a la misma corrida")
    ap.add_argument("--post-corte-paquetes", type=Path, help="carpeta post_corte/paquetes con los documentos del lote")
    ap.add_argument("--gold-experto", type=Path, help="gold_experto.json (adjudicación experta en los no unánimes): análisis de sensibilidad 2, descriptivo y fuera de Holm, fijado en la orden con su huella")
    ap.add_argument("--unanimes", type=Path, help="unanimes_es_obligacion.json de la integración: análisis de sensibilidad descriptivo (fuera de Holm), fijado en la orden con su huella")
    ap.add_argument("--gold-aparte", type=Path)
    ap.add_argument("--predicciones-aparte", type=Path)
    ap.add_argument("--tope-gasto-usd", type=float, default=TOPE_GASTO_POR_DEFECTO, help="con --preparar-orden: tope de los brazos de API que fija la orden")
    a = ap.parse_args(argv)
    try:
        if a.preparar_orden:
            faltan = [k for k in ("gold_final", "seleccion") if getattr(a, k) is None]
            if faltan:
                raise EvaluacionNoAutorizada(f"preparar la orden exige: {', '.join('--' + k.replace('_', '-') for k in faltan)}")
            ruta = preparar_orden(a.gold_final, a.seleccion, a.salida, a.post_corte_gold, a.piloto_gold, modelos_dir=a.modelos_dir, corridas=a.corridas, tope_gasto_usd=a.tope_gasto_usd,
                                  post_corte_manifiesto=a.post_corte_manifiesto, unanimes=a.unanimes, gold_experto=a.gold_experto)
            print(json.dumps({"orden_borrador": str(ruta), "falta": "autorizada_por y fecha (los llena la investigadora al firmar)"}, ensure_ascii=False))
            return 0
        if a.preparar_orden_aparte or a.real_aparte:
            faltan = [k for k in ("gold_aparte", "predicciones_aparte") + (("orden",) if a.real_aparte else ()) if getattr(a, k) is None]
            if faltan:
                raise EvaluacionNoAutorizada(f"este modo exige: {', '.join('--' + k.replace('_', '-') for k in faltan)}")
            if a.preparar_orden_aparte:
                print(json.dumps({"orden_borrador": str(preparar_orden_aparte(a.gold_aparte, a.predicciones_aparte, a.salida)), "falta": "autorizada_por y fecha"}, ensure_ascii=False))
                return 0
            res = correr_aparte(a.gold_aparte, a.predicciones_aparte, a.orden, a.salida, n_boot=a.n_boot)
            print(json.dumps({"n_fragmentos": res["n_fragmentos"], "brazos": len(res["brazos"]), "salida": str(a.salida)}, ensure_ascii=False))
            return 0
        if a.sintetico:
            r = correr_sintetico(a.salida, n=a.n, n_boot=min(a.n_boot, 500))
        else:
            requeridos = ("gold_final", "seleccion", "orden") + (("modelos_dir", "corridas") if a.generar_predicciones else ("predicciones",))
            faltan = [k for k in requeridos if getattr(a, k) is None]
            if faltan:
                raise EvaluacionNoAutorizada(f"el modo real exige: {', '.join('--' + k.replace('_', '-') for k in faltan)}")
            if a.generar_predicciones and (a.gold_manifiesto is None or a.gold_paquetes is None):
                raise EvaluacionNoAutorizada("el texto del gold sale de los paquetes de anotadores (el de fragmentos.parquet está en blanco): se exige --gold-manifiesto y --gold-paquetes")
            gen = {"modelos_dir": a.modelos_dir, "corridas": a.corridas, "leer_textos": lambda ids, pq=a.parquet, m=a.gold_manifiesto, g=a.gold_paquetes: _leer_textos_de_test(ids, pq, m, g)} if a.generar_predicciones else None
            if gen and a.post_corte_manifiesto:
                if a.post_corte_paquetes is None:
                    raise EvaluacionNoAutorizada("el post-corte en la misma corrida exige --post-corte-paquetes")
                gen["post_corte"] = {"manifiesto": a.post_corte_manifiesto, "paquetes": a.post_corte_paquetes}
            r = correr_real(a.gold_final, a.predicciones, a.seleccion, a.orden, a.salida, a.post_corte_gold, a.post_corte_predicciones, a.piloto_gold, a.piloto_predicciones, n_boot=a.n_boot, generar=gen, unanimes=a.unanimes, gold_experto=a.gold_experto)
    except EvaluacionNoAutorizada as e:
        print("EVALUACIÓN NO EJECUTADA:", e, file=sys.stderr)
        return 2
    res = r["resultado"]
    print(json.dumps({"n_fragmentos": res["n_fragmentos"], "brazos": len(res["brazos"]), "contrastes": len(res["contrastes"]),
                      "conjuntos_aparte": {k: v["n_fragmentos"] for k, v in res["conjuntos_aparte"].items()}, "salida": str(a.salida)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
