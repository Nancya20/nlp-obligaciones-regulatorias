"""Análisis de sensibilidad de los contrastes H1-H3 (2026-11-22): los mismos contrastes de la familia registrada (McNemar exacto + Holm sobre toda la familia),
recalculados con las predicciones YA GUARDADAS de la puerta 3 sobre (a) el subconjunto de fragmentos unánimes en es_obligacion y (b) el gold con adjudicación experta
(mismos fragmentos que el principal, etiqueta experta en los no unánimes).

No cambia la evaluación de la puerta 3, no vuelve a predecir, no llama a ninguna API y no abre texto: solo lee ETIQUETAS del gold congelado y los archivos de predicciones, por `src.guard`
con el propósito `analisis_post_eval`. Es descriptivo y está fuera de la familia de Holm de la evaluación principal: no cambia ninguna conclusión de la tesis.

Para cada contraste compara con la evaluación principal con el criterio de lectura registrado antes de calcular (ver `veredicto`): «se mantiene», «se debilita» o «se invierte»; y,
declarados aparte, «se refuerza» y «sin sentido comparable». Recalcula también el principal con el mismo código y declara si reproduce los p y p de Holm guardados en `resultados_finales.json`.

Uso:  python -m src.evaluacion.sensibilidad_contrastes --gold-final G --unanimes U --gold-experto E --predicciones P --seleccion S --resultados R --salida DIR
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from .. import guard
from ..banco.corrida import SIN_PREDICCION
from ..eval import comparacion as cmp
from . import evaluacion_final as ef

PROPOSITO = "analisis_post_eval"
NOTA = ("Análisis de sensibilidad (2026-11-22, posterior a la corrida y declarado como tal): los contrastes de la familia registrada (McNemar exacto, Holm sobre toda la familia) con las predicciones guardadas, "
        "sobre el subconjunto unánime en es_obligacion y sobre el gold con adjudicación experta. Descriptivo, fuera de la familia de Holm de la evaluación principal; no modifica sus conclusiones.")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def contrastes_de(gold: dict, predicciones: dict, seleccion: dict) -> list[dict]:
    """La familia registrada sobre los fragmentos de `gold` (Holm sobre toda la familia). Un fragmento sin predicción cuenta como error."""
    ids = sorted(gold)
    g = [gold[i] for i in ids]
    P = {b: [p.get(i, SIN_PREDICCION) for i in ids] for b, p in predicciones.items()}
    familia, _ = cmp.familia_de_contrastes(list(P), seleccion)
    filas = cmp.comparar_familia(g, P, familia).to_dict("records")
    return [{k: (None if v != v else v) if isinstance(v, float) else v for k, v in f.items()} for f in filas]


MANTIENE, DEBILITA, INVIERTE = "se mantiene", "se debilita", "se invierte"
REFUERZA, SIN_SENTIDO = "se refuerza", "sin sentido comparable"


def sentido(x: dict) -> int:
    """Sentido de la diferencia de un contraste: +1 si A acierta donde B falla más veces que al revés (b > c), -1 si c > b, 0 si b = c."""
    d = x["b_a_acierta_b_falla"] - x["c_a_falla_b_acierta"]
    return (d > 0) - (d < 0)


def veredicto(principal: dict, otro: dict) -> str:
    """Criterio de lectura (registrado el 2026-11-22 ANTES de calcular): «se mantiene» = conserva el sentido de la diferencia y la decisión (significativo o no) tras Holm;
    «se debilita» = conserva el sentido pero pierde la significancia; «se invierte» = cambia el sentido de la diferencia (aunque ninguno sea significativo).
    Dos casos que ese criterio no nombra se reportan con su propia etiqueta, sin esconderlos: «se refuerza» (conserva el sentido y gana la significancia) y
    «sin sentido comparable» (b = c en uno solo de los dos: el sentido no está definido)."""
    sp, so = sentido(principal), sentido(otro)
    p, o = bool(principal["rechaza"]), bool(otro["rechaza"])
    if sp * so < 0:
        return INVIERTE
    if (sp == 0) != (so == 0):
        return SIN_SENTIDO
    if p == o:
        return MANTIENE
    return DEBILITA if p else REFUERZA


def _celda(c: dict) -> dict:
    return {"n": c["n"], "b_a_acierta_b_falla": c["b_a_acierta_b_falla"], "c_a_falla_b_acierta": c["c_a_falla_b_acierta"], "p": c["p"], "p_holm": c["p_holm"], "rechaza": c["rechaza"], "gana": c.get("gana")}


def comparar(referencia: list[dict], otro: list[dict]) -> list[dict]:
    """Etiqueta de cada contraste de `otro` frente a la MISMA fila de `referencia` (el conjunto con el que se compara: el principal de 134, o el principal restringido a los mismos fragmentos)."""
    ref = {c["id"]: c for c in referencia}
    out = []
    for c in otro:
        base = ref[c["id"]]
        out.append({"id": c["id"], "hipotesis": c["hipotesis"], "a": c["a"], "b": c["b"], "criterio": c["criterio"], "referencia": _celda(base), "sensibilidad": _celda(c), "veredicto": veredicto(base, c)})
    return out


def reproduce(recalculado: list[dict], guardado: list[dict], tol: float = 1e-9) -> bool:
    g = {c["id"]: c for c in guardado}
    return set(g) == {c["id"] for c in recalculado} and all(abs(c["p"] - g[c["id"]]["p"]) <= tol and abs(c["p_holm"] - g[c["id"]]["p_holm"]) <= tol and bool(c["rechaza"]) == bool(g[c["id"]]["rechaza"])
                                                              for c in recalculado)


CONJUNTOS = ("sensibilidad_unanimes", "principal_en_adjudicados", "gold_experto_en_adjudicados", "gold_experto_134")


def calcular(gold: dict, docs: dict, unanimes_ids: list, experto: dict, predicciones: dict, seleccion: dict, guardado: list[dict]) -> dict:
    """Cinco conjuntos de contrastes con la misma familia y Holm sobre toda la familia de cada uno:
      principal (134)                      = referencia de las etiquetas 1 y 3;
      1. unánimes con el gold principal    (n = unánimes) frente al principal de 134: efecto del tamaño y de quitar los casos difíciles;
      2. principal restringido a los adjudicados (los 134 menos los unánimes; los 54) frente al principal de 134: el mismo efecto en el complemento;
      3. gold experto en esos mismos adjudicados frente al PRINCIPAL EN ESOS MISMOS adjudicados (no frente a los 134): la etiqueta del gold experto;
      4. gold experto de los 134 (descriptivo) frente al principal de 134."""
    ids_un = sorted(set(unanimes_ids))
    ids_adj = sorted(set(gold) - set(ids_un))
    principal = contrastes_de(gold, predicciones, seleccion)
    un = contrastes_de({i: gold[i] for i in ids_un}, predicciones, seleccion)
    p_adj = contrastes_de({i: gold[i] for i in ids_adj}, predicciones, seleccion)
    e_adj = contrastes_de({i: experto[i] for i in ids_adj}, predicciones, seleccion)
    e_134 = contrastes_de(experto, predicciones, seleccion)
    res = {"nota": NOTA, "n_principal": len(gold), "n_unanimes": len(ids_un), "n_adjudicados": len(ids_adj), "n_gold_experto": len(experto),
           "n_documentos": {"principal": len({docs[i] for i in gold}), "unanimes": len({docs[i] for i in ids_un}), "adjudicados": len({docs[i] for i in ids_adj})},
           "experto_igual_al_principal_en_los_unanimes": all(experto[i] == gold[i] for i in ids_un),
           "reproduce_el_principal_guardado": reproduce(principal, guardado), "seleccion": seleccion,
           "sensibilidad_unanimes": comparar(principal, un), "principal_en_adjudicados": comparar(principal, p_adj),
           "gold_experto_en_adjudicados": comparar(p_adj, e_adj), "gold_experto_134": comparar(principal, e_134)}
    res["referencias"] = {"sensibilidad_unanimes": "principal (134)", "principal_en_adjudicados": "principal (134)", "gold_experto_en_adjudicados": "principal en los mismos adjudicados", "gold_experto_134": "principal (134)"}
    for c in CONJUNTOS:
        cuenta: dict = {}
        for f in res[c]:
            cuenta[f["veredicto"]] = cuenta.get(f["veredicto"], 0) + 1
        res[f"resumen_{c}"] = cuenta
    return res


def escribir(res: dict, salida: Path) -> dict:
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "sensibilidad_contrastes.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(salida / "sensibilidad_contrastes.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["conjunto", "referencia", "id", "hipotesis", "criterio", "n_referencia", "b_ref", "c_ref", "p_holm_ref", "rechaza_ref", "n", "b", "c", "p", "p_holm", "rechaza", "veredicto"])
        for c in CONJUNTOS:
            for f in res[c]:
                r, s = f["referencia"], f["sensibilidad"]
                w.writerow([c, res["referencias"][c], f["id"], f["hipotesis"], f["criterio"], r["n"], r["b_a_acierta_b_falla"], r["c_a_falla_b_acierta"], r["p_holm"], r["rechaza"],
                            s["n"], s["b_a_acierta_b_falla"], s["c_a_falla_b_acierta"], s["p"], s["p_holm"], s["rechaza"], f["veredicto"]])
    man = {n: _sha((salida / n).read_bytes()) for n in ("sensibilidad_contrastes.json", "sensibilidad_contrastes.csv")}
    (salida / "MANIFEST_sensibilidad_contrastes.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    return man


def correr(gold_final: Path, unanimes: Path, gold_experto: Path, predicciones: Path, seleccion: Path, resultados: Path, salida: Path) -> dict:
    guard.autorizar_test("sensibilidad de los contrastes H1-H3 con las predicciones guardadas (solo etiquetas del gold congelado; sin texto, sin API)", PROPOSITO, gold=True)
    gold, docs = ef._leer_gold(gold_final)
    experto, _ = ef._leer_gold(gold_experto)
    if set(experto) != set(gold):
        raise ef.EvaluacionNoAutorizada("el gold experto debe tener los mismos fragmentos que el gold principal")
    ids_un = ef._ids_unanimes(unanimes, gold_final)
    pred, _ = ef._leer_predicciones(predicciones)
    if not pred:
        raise ef.EvaluacionNoAutorizada("no hay predicciones en la carpeta")
    sel = json.loads(Path(seleccion).read_text(encoding="utf-8"))
    guardado = json.loads(Path(resultados).read_text(encoding="utf-8"))["contrastes"]
    res = calcular(gold, docs, ids_un, experto, pred, sel, guardado)
    return {"resultado": res, "manifest": escribir(res, salida)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("gold-final", "unanimes", "gold-experto", "predicciones", "seleccion", "resultados", "salida"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        r = correr(a.gold_final, a.unanimes, a.gold_experto, a.predicciones, a.seleccion, a.resultados, a.salida)
    except ef.EvaluacionNoAutorizada as e:
        print("NO CALCULADO:", e, file=sys.stderr)
        return 2
    res = r["resultado"]
    print(json.dumps({"reproduce_el_principal_guardado": res["reproduce_el_principal_guardado"], "n": {"principal": res["n_principal"], "unanimes": res["n_unanimes"], "adjudicados": res["n_adjudicados"]},
                      **{c: res[f"resumen_{c}"] for c in CONJUNTOS}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
