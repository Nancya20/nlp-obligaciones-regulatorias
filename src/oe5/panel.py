"""Panel de expertos del OE5: selección de los ~20 fragmentos de validation, hojas por experto (con fase ciega y controles) y análisis de las respuestas.

SOLO validation: `seleccionar_items` rechaza cualquier fragmento cuyo split no sea `val` (nunca test ni gold). Las predicciones vienen del sistema seleccionado
(por ejemplo, `predicciones.jsonl` del banco); aquí no se llama a ningún modelo. La clave (qué ítem es real o de control y cuál es la propuesta) NO va a los expertos.

Diseño del formulario: fase 1 ciega (los expertos clasifican `n_ciegos` fragmentos sin ver ninguna propuesta); fase 2 de revisión (los `n` fragmentos con la propuesta
del sistema, entre ellos los mismos ciegos con otro identificador, más los controles inventados: unos con propuesta correcta y otros con propuesta equivocada, para medir
si el experto lee o solo acepta). Comparar la fase 1 con la 2 sobre los mismos fragmentos mide el sesgo de anclaje.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..agreement.acuerdo import kappa_fleiss

CAMPOS_RESPUESTA = ("respuesta_es_obligacion", "respuesta_tipo", "respuesta_destinatario", "juicio_evidencia", "acuerdo_global", "comentario", "minutos")
SIN_DESTINATARIO = "ninguno"


def _tipo(pred: dict) -> str:
    return pred["pares"][0]["tipo"]


def _dest(pred: dict) -> str:
    d = pred["pares"][0]["destinatario"] if pred.get("pares") else None
    return d if d else SIN_DESTINATARIO


def seleccionar_items(predicciones: list[dict], fragmentos: pd.DataFrame, *, n: int = 20, n_ciegos: int = 6, semilla: int = 42, max_por_doc: int = 3,
                      controles: list[dict] | None = None) -> tuple[list[dict], pd.DataFrame]:
    """Devuelve (`items`, `clave`). `predicciones`: dicts con frag_id, doc_id y prediccion (decisión del esquema aprobado o "SIN_PREDICCION").
    `fragmentos` trae frag_id, split y texto. Estratifica por tipo (mínimo 3 de cada tipo si hay), a lo sumo `max_por_doc` por documento, semilla fija."""
    frag = fragmentos.set_index("frag_id")
    cand = []
    for p in predicciones:
        d = p.get("prediccion")
        if not isinstance(d, dict) or d.get("es_obligacion") != "si" or not d.get("pares"):
            continue
        if p["frag_id"] not in frag.index:
            raise ValueError(f"fragmento desconocido: {p['frag_id']}")
        if frag.loc[p["frag_id"], "split"] != "val":
            raise ValueError("el panel solo usa fragmentos de validation (split 'val'); se encontró otro split")
        cand.append({"frag_id": p["frag_id"], "doc_id": p["doc_id"], "prediccion": d, "texto": frag.loc[p["frag_id"], "texto"], "tipo": _tipo(d)})
    rng = np.random.default_rng(semilla)
    cand = [cand[i] for i in rng.permutation(len(cand))]
    por_tipo = {}
    for c in cand:
        por_tipo.setdefault(c["tipo"], []).append(c)
    tipos = sorted(por_tipo)
    cuota = {t: min(len(por_tipo[t]), max(3, round(n * len(por_tipo[t]) / max(1, len(cand))))) for t in tipos}
    while sum(cuota.values()) > n:                                     # recorta el tipo con más ítems por encima de 3
        t = max((t for t in tipos if cuota[t] > min(3, len(por_tipo[t]))), key=lambda t: cuota[t], default=None)
        if t is None:
            break
        cuota[t] -= 1
    elegidos, por_doc = [], {}
    for t in tipos:
        n_t = 0
        for c in por_tipo[t]:
            if n_t >= cuota[t]:
                break
            if por_doc.get(c["doc_id"], 0) >= max_por_doc:
                continue
            elegidos.append(c)
            por_doc[c["doc_id"]] = por_doc.get(c["doc_id"], 0) + 1
            n_t += 1
    resto = [c for c in cand if c not in elegidos]
    for c in resto:                                                    # completa hasta n con lo que quede, respetando el tope por documento
        if len(elegidos) >= n:
            break
        if por_doc.get(c["doc_id"], 0) < max_por_doc:
            elegidos.append(c)
            por_doc[c["doc_id"]] = por_doc.get(c["doc_id"], 0) + 1
    elegidos = elegidos[:n]
    ciegos, vistos = [], {t: [c for c in elegidos if c["tipo"] == t] for t in tipos}
    while len(ciegos) < min(n_ciegos, len(elegidos)):                  # reparte los ciegos entre tipos (uno por tipo, en turnos)
        avanzo = False
        for t in tipos:
            if vistos[t] and len(ciegos) < n_ciegos:
                ciegos.append(vistos[t].pop(0))
                avanzo = True
        if not avanzo:
            break
    items, filas = [], []
    for k, c in enumerate(ciegos, 1):
        items.append({"id_item": f"B{k}", "fase": "1_ciega", "texto": c["texto"], "propuesta": None})
        filas.append({"id_item": f"B{k}", "fase": "1_ciega", "frag_id": c["frag_id"], "clase_item": "real", "propuesta_correcta": None, "par_ciego": f"R:{c['frag_id']}"})
    fase2 = [{"frag_id": c["frag_id"], "texto": c["texto"], "propuesta": c["prediccion"], "clase_item": "real", "propuesta_correcta": None} for c in elegidos]
    for k, ct in enumerate(controles or [], 1):
        fase2.append({"frag_id": f"control-{ct['id']}", "texto": ct["texto"], "propuesta": ct["propuesta"], "clase_item": "control", "propuesta_correcta": bool(ct["correcta"])})
    orden = rng.permutation(len(fase2))
    for k, i in enumerate(orden, 1):
        it = fase2[i]
        idi = f"R{k:02d}"
        items.append({"id_item": idi, "fase": "2_revision", "texto": it["texto"], "propuesta": it["propuesta"]})
        filas.append({"id_item": idi, "fase": "2_revision", "frag_id": it["frag_id"], "clase_item": it["clase_item"], "propuesta_correcta": it["propuesta_correcta"],
                      "par_ciego": next((f"B{j}" for j, c in enumerate(ciegos, 1) if c["frag_id"] == it["frag_id"]), None)})
    return items, pd.DataFrame(filas)


def hojas_por_experto(items: list[dict], expertos: list[str], semilla: int = 42) -> dict[str, pd.DataFrame]:
    """Una hoja por experto (código E1…): fase 1 primero (orden propio), luego la fase 2 en otro orden. Columnas de respuesta vacías para completar."""
    hojas = {}
    for e_i, e in enumerate(expertos):
        rng = np.random.default_rng(semilla + 1000 + e_i)
        f1 = [it for it in items if it["fase"] == "1_ciega"]
        f2 = [it for it in items if it["fase"] == "2_revision"]
        filas = []
        for it in [f1[i] for i in rng.permutation(len(f1))] + [f2[i] for i in rng.permutation(len(f2))]:
            p = it["propuesta"]
            filas.append({"experto": e, "id_item": it["id_item"], "fase": it["fase"], "texto": it["texto"],
                          "propuesta_es_obligacion": p["es_obligacion"] if p else "", "propuesta_tipo": _tipo(p) if p else "",
                          "propuesta_destinatario": _dest(p) if p else "", "propuesta_evidencia": p["evidencia"] if p else "",
                          **{c: "" for c in CAMPOS_RESPUESTA}})
        hojas[e] = pd.DataFrame(filas)
    return hojas


def cargar_controles(ruta: Path) -> list[dict]:
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def analizar_panel(respuestas: pd.DataFrame, clave: pd.DataFrame) -> dict:
    """`respuestas`: las hojas completadas (concatenadas). Devuelve acuerdo con la propuesta por campo (IC de Wilson, solo ítems reales de la fase 2), κ de Fleiss entre
    expertos en es_obligacion y tipo, tasa de aciertos en controles y comparación ciega vs con propuesta (anclaje) en los fragmentos repetidos."""
    r = respuestas.merge(clave, on=["id_item", "fase"], how="left")
    f2 = r[(r.fase == "2_revision") & (r.clase_item == "real")]
    out = {"n_expertos": int(r.experto.nunique()), "n_items_reales": int(f2.id_item.nunique())}
    ac = {}
    for campo, resp, prop in (("es_obligacion", "respuesta_es_obligacion", "propuesta_es_obligacion"), ("tipo", "respuesta_tipo", "propuesta_tipo"),
                              ("destinatario", "respuesta_destinatario", "propuesta_destinatario")):
        sub = f2[f2[resp].astype(str) != ""]
        k = int((sub[resp].astype(str) == sub[prop].astype(str)).sum())
        ac[campo] = {"acuerdos": k, "n": len(sub), "proporcion": k / len(sub) if len(sub) else float("nan"), "ic95_wilson": wilson(k, len(sub))}
    sub = f2[f2.juicio_evidencia.astype(str) != ""]
    k = int((sub.juicio_evidencia == "adecuada").sum())
    ac["evidencia_adecuada"] = {"acuerdos": k, "n": len(sub), "proporcion": k / len(sub) if len(sub) else float("nan"), "ic95_wilson": wilson(k, len(sub))}
    out["acuerdo_con_la_propuesta"] = ac
    for campo, resp in (("es_obligacion", "respuesta_es_obligacion"), ("tipo", "respuesta_tipo")):
        datos = {}
        for _, f in f2[f2[resp].astype(str) != ""].iterrows():
            datos.setdefault(f.id_item, {})[f.experto] = f[resp]
        out[f"kappa_fleiss_expertos_{campo}"] = kappa_fleiss(datos, estricto=False) if len(datos) and r.experto.nunique() >= 2 else None
    ctl = r[(r.fase == "2_revision") & (r.clase_item == "control") & (r.acuerdo_global.astype(str) != "")]
    ok = ((ctl.propuesta_correcta == True) & (ctl.acuerdo_global == "acepta")) | ((ctl.propuesta_correcta == False) & (ctl.acuerdo_global == "corrige"))   # noqa: E712
    out["controles"] = {"n": len(ctl), "aciertos": int(ok.sum()), "proporcion": float(ok.mean()) if len(ctl) else float("nan")}
    pares = []
    for _, b in r[(r.fase == "1_ciega") & r.par_ciego.notna()].iterrows():
        rev = r[(r.fase == "2_revision") & (r.experto == b.experto) & (r.par_ciego == b.id_item)]
        if len(rev):
            x = rev.iloc[0]
            pares.append({"ciega_igual_propuesta": str(b.respuesta_tipo) == str(x.propuesta_tipo), "revision_igual_propuesta": str(x.respuesta_tipo) == str(x.propuesta_tipo)})
    out["anclaje_tipo"] = {"n_pares": len(pares), "acuerdo_ciego": float(np.mean([p["ciega_igual_propuesta"] for p in pares])) if pares else float("nan"),
                           "acuerdo_con_propuesta_a_la_vista": float(np.mean([p["revision_igual_propuesta"] for p in pares])) if pares else float("nan")}
    return out
