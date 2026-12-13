"""Integración del gold final: une los exports de los dos anotadores de cada pareja y la adjudicación a ciegas en UN gold, por MAYORÍA DE TRES por eje (decisión de la investigadora, 2026-11-17, fijada ANTES de recibir ninguna entrega).

Regla. Se adjudican a ciegas los 134 fragmentos del gold (regla ciega al contenido), así que cada fragmento tiene TRES anotaciones: las dos de la pareja (guía v2.2/v2.2.1) y la del adjudicador (guía v2.3).
Primero se aplican las reglas de consistencia a cada anotación POR SEPARADO: clase (a) R4, R5 y R7 se resuelven solas (se ignora el subtipo con «sí», se descarta el par vacío, se colapsan los pares repetidos);
y la exclusión por eje (política `por_eje`): R6 y R8 excluyen a esa anotación SOLO de tipo y destinatario (su `es_obligacion` cuenta); R9, R0, R1, R2 y R3 la excluyen de todos los ejes. Una anotación excluida de un eje no vota en él.
Luego se vota por eje; el gold final NO es solo el adjudicador:
  - `es_obligacion`: la etiqueta con al menos 2 votos de los válidos. Si la pareja coincide, gana esa etiqueta; si difiere, desempata el adjudicador. Sin 2 votos iguales (p. ej. un anotador excluido y los otros dos en desacuerdo): el fragmento se EXCLUYE de la evaluación principal y se reporta el número (no bloquea el gold); si los excluidos superan el 5 % del gold, el informe lo marca y el comando avisa para consultarlo con el tutor ANTES de congelar.
  - `tipo` (conjunto), solo en los fragmentos con `es_obligacion` = sí en el gold: un tipo entra si lo marcan al menos 2 de las anotaciones que votan en tipo. Si ninguno llega a 2, el fragmento NO queda pendiente: cuenta en el eje extracción (`es_obligacion` = sí) y se EXCLUYE solo del eje tipo (y de destinatario), coherente con la exclusión por eje (`sin_tipo` en la decisión); se reporta.
  - destinatario: la misma regla por PAR (tipo, destinatario); es descriptivo. Un tipo que entró por mayoría pero cuyos pares no tienen 2 votos (los tres destinatarios distintos) toma los destinatarios del adjudicador para ese tipo
    (desempate declarado, el mismo papel que en es_obligacion) y, si el adjudicador no marcó ese tipo, queda con destinatario vacío; ambos casos se cuentan en el informe como `destinatario_sin_mayoria`.
Con una lista de adjudicación que no cubra todo el gold, el comando se NIEGA (la regla exige adjudicar todo); `--permitir-lista-parcial` deja pasar los fragmentos fuera de la lista con la etiqueta de acuerdo de la pareja.

Informe (cifras, sin etiquetas): cuántas veces el adjudicador quedó en MINORÍA (su etiqueta distinta de la del gold) por eje, el acuerdo adjudicador–pareja cuando la pareja coincide, con cuál de los dos de la pareja coincidió cuando difieren,
los pendientes y su motivo, y las versiones de la guía (pareja v2.2/v2.2.1; adjudicador v2.3). El adjudicador recibe la MISMA consistencia por anotación que la pareja (plan §10; `votos_de_adjudicacion`): R6 y R8 lo excluyen solo de tipo y destinatario (su es_obligacion cuenta); valor no permitido (R3), R1, R2 y R9, de todos los ejes; clase (a) se resuelve sola. Un documento con error de consistencia NO deja pendiente el fragmento: solo queda pendiente si falta por completo en el CSV. El informe cuenta las anotaciones excluidas por eje y por regla (`anotaciones_excluidas`; solo conteos).

Salidas (FUERA del repositorio; contienen etiquetas): `gold_final.json` (solo si NO hay pendientes), `gold_provisional.json` (con `--provisional`, plan B: cierra los fragmentos cuya pareja ya coincide y marca cada uno) o
`gold_parcial.json`; `informe_integracion.json`, `pendientes.csv` y `HUELLA_gold.txt` (SHA-256 del archivo escrito). Formato compatible con `src.evaluacion.evaluacion_final` (`frag_id`, `doc_id`, `decision`) más `origen`, `version_guia` y `estado`.
**Este módulo no congela nada**: el congelamiento (puerta 2) lo ordena la investigadora. Acceso por `src.guard` con el propósito `gold_acuerdo` (lee las etiquetas del gold antes de congelarlo; requiere aprobación previa de la
investigadora para cada corrida real). No abre el gold congelado ni el test.

Uso:  python -m src.analysis.integracion_gold --usuarios usuarios_A1_A4.json --entregas CARPETA --gold-privado gold/privado --paquetes gold/paquetes --lista adjudicacion_gold_todos.csv
        --adjudicacion A1=RUTA/adjudicacion.csv --adjudicacion A2=... --salida SALIDA [--provisional] [--permitir-lista-parcial] [--derivados CARPETA] [--registro-accesos RUTA]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from .. import guard
from .acuerdo_gold import CLASE_A, SOLO_TIPO, AcuerdoInvalido, leer_export
from .adjudicacion_gold import AdjudicacionInvalida, votos_de_adjudicacion
from .control_gold import _zip_de
from .recepcion_piloto import CODIGOS

PROPOSITO = "gold_acuerdo"
TIPOS = ("mandato", "prohibicion", "habilitacion")
VERSION_PAREJA = "v2.2/v2.2.1"
VERSION_ADJUDICADOR = "v2.3"
ORIGEN = "mayoría de tres por eje (pareja v2.2/v2.2.1 + adjudicador v2.3)"


class IntegracionInvalida(RuntimeError):
    pass


def voto_de_registro(rec: dict | None) -> tuple[str | None, frozenset | None]:
    """(es, pares) de UNA anotación tras la consistencia. `es`: 'si' | 'no' | None (no vota en es_obligacion). `pares`: frozenset de (tipo, destinatario) | None (no vota en tipo ni destinatario).
    R4, R5 y R7 ya vienen resueltas en el registro (`leer_export` no cuenta el subtipo ni los pares vacíos y colapsa los repetidos); por eje: R6/R8 solo excluyen tipo y destinatario; el resto de la clase (b), todo."""
    if rec is None:
        return None, None
    b = {r for r in rec["reglas"] if r not in CLASE_A}
    if b - SOLO_TIPO or rec["es"] not in ("si", "no"):
        return None, None
    if rec["es"] == "no":
        return "no", frozenset()
    if b & SOLO_TIPO or not rec.get("pares"):
        return "si", None
    return "si", frozenset(rec["pares"])


def voto_de_adjudicacion(adj: dict) -> tuple[str | None, frozenset | None]:
    """(es, pares) del adjudicador con la misma convención que `voto_de_registro`: es None = no vota en ningún eje; («si», None) = vota solo en es_obligacion (R6/R8)."""
    es = adj.get("es")
    if es not in ("si", "no"):
        return None, None
    if es == "no":
        return "no", frozenset()
    return "si", (frozenset(adj["pares"]) if adj.get("pares") else None)


def exclusion_de_registro(rec: dict | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(ejes de los que queda excluida una anotación de la pareja, reglas que lo causan), con la misma lógica que `voto_de_registro`. Solo conteos; ningún valor."""
    if rec is None:
        return ("es_obligacion", "tipo", "destinatario"), ("sin_anotacion",)
    b = {r for r in rec["reglas"] if r not in CLASE_A}
    if b - SOLO_TIPO or rec["es"] not in ("si", "no"):
        return ("es_obligacion", "tipo", "destinatario"), tuple(sorted(b - SOLO_TIPO)) or ("sin_es_obligacion",)
    if rec["es"] == "no":
        return (), ()
    if b & SOLO_TIPO or not rec.get("pares"):
        return ("tipo", "destinatario"), tuple(sorted(b & SOLO_TIPO)) or ("sin_pares",)
    return (), ()


def exclusion_de_adjudicacion(adj: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if adj.get("excluida") == "todos":
        return ("es_obligacion", "tipo", "destinatario"), tuple(r for r in adj.get("reglas", []) if r in ("R1", "R2", "R3", "R9"))
    if adj.get("excluida") == "tipo_destinatario":
        return ("tipo", "destinatario"), tuple(r for r in adj.get("reglas", []) if r in ("R6", "R8"))
    return (), ()


def _tipos(pares: frozenset) -> frozenset:
    return frozenset(t for t, _ in pares)


def _dests(pares: frozenset) -> frozenset:
    return frozenset(d if d is not None else "vacio" for _, d in pares)


def mayoria(votos: list[tuple[str | None, frozenset | None]], adj: tuple | None) -> tuple[dict | None, dict]:
    """(decisión del gold | None, notas). `votos`: los votos de la pareja y del adjudicador (el adjudicador, al final, si existe); `adj`: el voto del adjudicador (para el desempate de destinatario)."""
    notas = {"motivo_pendiente": None, "excluir": False, "sin_tipo": False, "destinatario_desempatado": 0, "destinatario_sin_mayoria": 0}
    cuenta = Counter(e for e, _ in votos if e is not None)
    ganadores = [e for e, n in cuenta.items() if n >= 2]
    if not ganadores:
        notas["motivo_pendiente"] = "sin mayoría en es_obligacion (menos de dos anotaciones válidas iguales): excluido de la evaluación principal"
        notas["excluir"] = True
        return None, notas
    es = ganadores[0]
    if es == "no":
        return {"es": "no", "pares": frozenset()}, notas
    votos_pares = [p for _, p in votos if p is not None]
    tipos_ganadores = {t for t in TIPOS if sum(t in _tipos(p) for p in votos_pares) >= 2}
    if not tipos_ganadores:                                    # «sí» sin ningún tipo con 2 votos: cuenta en extracción, se excluye solo del eje tipo
        notas["sin_tipo"] = True
        return {"es": "si", "pares": frozenset(), "sin_tipo": True}, notas
    pares = set()
    for t in sorted(tipos_ganadores):
        con_mayoria = {par for p in votos_pares for par in p if par[0] == t and sum(par in q for q in votos_pares) >= 2}
        if con_mayoria:
            pares |= con_mayoria
            continue
        propios = {par for par in (adj[1] if adj and adj[1] is not None else frozenset()) if par[0] == t}
        if propios:
            pares |= propios
            notas["destinatario_desempatado"] += 1
        else:
            pares.add((t, None))
            notas["destinatario_sin_mayoria"] += 1
    return {"es": "si", "pares": frozenset(pares)}, notas


def _a_json(d: dict) -> dict:
    out = {"es_obligacion": d["es"], "pares": [{"tipo": t, "destinatario": x} for t, x in sorted(d["pares"], key=lambda p: (p[0], p[1] or ""))]}
    if d.get("sin_tipo"):
        out["sin_tipo"] = True                                  # lo lee `metricas_aprobado.normalizar`: cuenta en extracción, fuera del eje tipo
    return out


def _igual_pareja(va: tuple, vb: tuple) -> bool:
    return va[0] is not None and va == vb


def integrar(registros: dict, filas: list[dict], lista: list[dict], adjudicaciones: dict, errores_formato: list[str] | None = None, provisional: bool = False,
             exigir_todos: bool = True) -> tuple[list[dict], dict, list[dict]]:
    """(gold, informe, pendientes). `registros`: {código: {frag_id: registro de leer_export}}; `filas`: manifiesto del gold; `lista`: filas de la lista de adjudicación; `adjudicaciones`: {nombre_opaco: {"es", "subtipo", "pares"}}."""
    en_lista = {x["frag_id"]: x for x in lista}
    if exigir_todos and {f["frag_id"] for f in filas} - set(en_lista):
        raise IntegracionInvalida(f"la lista de adjudicación no cubre {len({f['frag_id'] for f in filas} - set(en_lista))} fragmentos del gold: la regla de la mayoría de tres exige adjudicar todos (use --permitir-lista-parcial solo para una prueba)")
    gold, pend, excl = [], [], []
    n_sin_tipo = 0
    diag = {"es_obligacion": Counter(), "tipo": Counter(), "destinatario": Counter()}
    pareja_difiere = Counter()
    n_pareja_coincide = n_pareja_difiere = destinatario_desempatado = destinatario_sin_mayoria = 0
    unanimes: list[str] = []
    excl_ejes = {"pareja": Counter(), "adjudicador": Counter()}
    excl_reglas = {"pareja": Counter(), "adjudicador": Counter()}
    for f in sorted(filas, key=lambda r: r["frag_id"]):
        fid, nombre = f["frag_id"], f["nombre_opaco"]
        a, b = f["pareja"].split("-")
        va, vb = voto_de_registro(registros.get(a, {}).get(fid)), voto_de_registro(registros.get(b, {}).get(fid))
        base = {"frag_id": fid, "doc_id": f["doc_id"]}
        adj_raw = adjudicaciones.get(nombre)
        for quien, r_ in (("pareja", registros.get(a, {}).get(fid)), ("pareja", registros.get(b, {}).get(fid))):
            ejes_, reglas_ = exclusion_de_registro(r_)
            excl_ejes[quien].update(ejes_)
            excl_reglas[quien].update(reglas_)
        if adj_raw is not None and fid in en_lista:
            ejes_, reglas_ = exclusion_de_adjudicacion(adj_raw)
            excl_ejes["adjudicador"].update(ejes_)
            excl_reglas["adjudicador"].update(reglas_)
        if fid not in en_lista:                                   # solo con --permitir-lista-parcial: etiqueta de acuerdo de la pareja
            if _igual_pareja(va, vb) and va[1] is not None:
                d = {"es": va[0], "pares": va[1] or frozenset()}
                gold.append({**base, "decision": _a_json(d), "origen": "acuerdo de la pareja (fuera de la lista de adjudicación)", "version_guia": VERSION_PAREJA, "estado": "final"})
            else:
                pend.append({"frag_id": fid, "motivo": "fuera de la lista de adjudicación y la pareja no coincide"})
            continue
        if adj_raw is None:
            if provisional and _igual_pareja(va, vb) and va[1] is not None:
                d = {"es": va[0], "pares": va[1] or frozenset()}
                gold.append({**base, "decision": _a_json(d), "origen": "acuerdo de la pareja (sin adjudicar)", "version_guia": VERSION_PAREJA, "estado": "provisional_sin_adjudicar"})
            else:
                pend.append({"frag_id": fid, "motivo": "sin adjudicación (falta el documento, o su fila tiene un error de formato)"})
            continue
        vc = voto_de_adjudicacion(adj_raw)
        if va[0] is not None and va[0] == vb[0] == vc[0]:                      # unánime en es_obligacion: las tres anotaciones votan y coinciden (análisis de sensibilidad, descriptivo)
            unanimes.append(fid)
        d, notas = mayoria([va, vb, vc], vc)
        if d is None:
            (excl if notas["excluir"] else pend).append({"frag_id": fid, "motivo": notas["motivo_pendiente"]})
            continue
        n_sin_tipo += bool(d.get("sin_tipo"))
        destinatario_desempatado += notas["destinatario_desempatado"]
        destinatario_sin_mayoria += notas["destinatario_sin_mayoria"]
        gold.append({**base, "decision": _a_json(d), "origen": ORIGEN, "version_guia": f"pareja {VERSION_PAREJA}; adjudicador {VERSION_ADJUDICADOR}", "estado": "final"})
        # diagnóstico: el adjudicador frente al gold (minoría) y frente a la pareja
        adj_d = {"es": vc[0], "pares": vc[1]}
        if adj_d["es"] is not None:                                                  # un adjudicador excluido de todos los ejes no cuenta en el diagnóstico de minoría
            if adj_d["es"] != d["es"]:
                diag["es_obligacion"]["minoria"] += 1
            elif d["es"] == "si" and not d.get("sin_tipo") and adj_d["pares"] is not None:
                if _tipos(adj_d["pares"]) != _tipos(d["pares"]):
                    diag["tipo"]["minoria"] += 1
                if adj_d["pares"] != d["pares"]:
                    diag["destinatario"]["minoria"] += 1
                diag["tipo"]["n"] += 1
                diag["destinatario"]["n"] += 1
            diag["es_obligacion"]["n"] += 1
        if va[0] is not None and vb[0] is not None and va[0] == vb[0]:                         # la pareja coincide en es_obligacion
            pareja_difiere["es_coincide_n"] += 1
            pareja_difiere["es_adj_coincide_con_la_pareja"] += vc[0] == va[0]
        if _igual_pareja(va, vb) and va[1] is not None and va[0] == "si":                       # la pareja coincide en toda la decisión
            n_pareja_coincide += 1
            pareja_difiere["pares_adj_coincide_con_la_pareja"] += vc[1] == va[1]
        elif va[0] is not None and vb[0] is not None and (va[0] != vb[0] or va[1] != vb[1]):
            n_pareja_difiere += 1
            pareja_difiere["difiere_con_el_primero" if vc == va else "difiere_con_el_segundo" if vc == vb else "difiere_con_ninguno"] += 1
    por_estado = Counter(g["estado"] for g in gold)
    completo = not pend and not por_estado.get("provisional_sin_adjudicar")
    informe = {"fragmentos_del_gold": len(filas), "fragmentos_en_el_gold": len(gold), "pendientes": len(pend), "completo": completo, "provisional": provisional,
               "por_estado": dict(por_estado), "por_origen": dict(Counter(g["origen"] for g in gold)),
               "regla": "mayoría de tres por eje (es_obligacion; tipo como conjunto, un tipo entra con al menos 2 votos; destinatario por par, descriptivo); consistencia aplicada a cada anotación por separado",
               "versiones_de_la_guia": {"pareja": VERSION_PAREJA, "adjudicador": VERSION_ADJUDICADOR},
               "adjudicacion": {"en_lista": len(en_lista), "recibidas": sum(1 for x in filas if x["frag_id"] in en_lista and adjudicaciones.get(x["nombre_opaco"]) is not None),
                                "adjudicador_en_minoria": {"es_obligacion": {"fragmentos": diag["es_obligacion"]["n"], "en_minoria": diag["es_obligacion"]["minoria"]},
                                                           "tipo": {"fragmentos_con_si": diag["tipo"]["n"], "en_minoria": diag["tipo"]["minoria"]},
                                                           "destinatario": {"fragmentos_con_si": diag["destinatario"]["n"], "en_minoria": diag["destinatario"]["minoria"]}},
                                "cuando_la_pareja_coincide_en_es_obligacion": {"fragmentos": pareja_difiere["es_coincide_n"], "el_adjudicador_coincide": pareja_difiere["es_adj_coincide_con_la_pareja"]},
                                "cuando_la_pareja_coincide_en_toda_la_decision_con_si": {"fragmentos": n_pareja_coincide, "el_adjudicador_coincide": pareja_difiere["pares_adj_coincide_con_la_pareja"]},
                                "cuando_la_pareja_difiere": {"fragmentos": n_pareja_difiere, "adjudicador_con_el_primero": pareja_difiere["difiere_con_el_primero"],
                                                             "adjudicador_con_el_segundo": pareja_difiere["difiere_con_el_segundo"], "adjudicador_con_ninguno": pareja_difiere["difiere_con_ninguno"]},
                                "destinatario_desempatado_por_el_adjudicador": destinatario_desempatado, "destinatario_sin_mayoria_registrado_con_el_del_adjudicador_o_vacio": destinatario_sin_mayoria},
               "excluidos_de_la_evaluacion_principal": {"sin_mayoria_en_es_obligacion": len(excl), "proporcion_del_gold": round(len(excl) / len(filas), 4) if filas else 0.0, "umbral": 0.05,
                                                        "supera_el_5_por_ciento": bool(filas and len(excl) / len(filas) > 0.05), "requiere_consultar_al_tutor_antes_de_congelar": bool(filas and len(excl) / len(filas) > 0.05),
                                                        "frag_ids": [e["frag_id"] for e in excl]},
               "si_sin_tipo_con_mayoria": {"fragmentos": n_sin_tipo, "tratamiento": "cuentan en el eje extracción (es_obligacion = sí) y se excluyen solo del eje tipo y de destinatario"},
               "unanimes_es_obligacion": {"fragmentos": len(unanimes), "proporcion_del_gold": round(len(unanimes) / len(filas), 4) if filas else 0.0, "frag_ids": sorted(unanimes),
                                    "uso": "análisis de sensibilidad: los mismos brazos sobre el subconjunto de fragmentos unánimes (3 de 3) en es_obligacion; descriptivo y fuera de la familia de Holm"},
               "anotaciones_excluidas": {q: {"por_eje": dict(excl_ejes[q]), "por_regla": dict(excl_reglas[q])} for q in ("pareja", "adjudicador")},
               "pendientes_por_motivo": dict(Counter(p["motivo"] for p in pend)), "errores_de_formato_de_las_adjudicaciones": list(errores_formato or [])}
    return gold, informe, pend


def escribir(salida: Path, gold: list[dict], informe: dict, pend: list[dict]) -> Path:
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    nombre = "gold_final.json" if informe["completo"] else ("gold_provisional.json" if informe["provisional"] else "gold_parcial.json")
    ruta = salida / nombre
    ruta.write_text(json.dumps(gold, ensure_ascii=False, indent=1), encoding="utf-8")
    (salida / "informe_integracion.json").write_text(json.dumps({**informe, "archivo_del_gold": nombre}, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(salida / "pendientes.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["frag_id", "motivo"])
        w.writerows((p["frag_id"], p["motivo"]) for p in pend)
    with open(salida / "exclusiones.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["frag_id", "tratamiento"])
        w.writerows((i, "excluido de la evaluación principal: sin mayoría en es_obligacion") for i in informe["excluidos_de_la_evaluacion_principal"]["frag_ids"])
        w.writerows((g_["frag_id"], "«sí» sin tipo con mayoría: cuenta en extracción y se excluye solo del eje tipo y de destinatario") for g_ in gold if g_["decision"].get("sin_tipo"))
    un = informe["unanimes_es_obligacion"]["frag_ids"]
    ruta_un = salida / "unanimes_es_obligacion.json"
    ruta_un.write_text(json.dumps({"descripcion": "fragmentos con es_obligacion unánime (3 de 3 anotaciones válidas iguales); subconjunto del gold para el análisis de sensibilidad", "frag_ids": un}, ensure_ascii=False, indent=1), encoding="utf-8")
    (salida / "HUELLA_unanimes.txt").write_text(f"{hashlib.sha256(ruta_un.read_bytes()).hexdigest()}  unanimes_es_obligacion.json  ({len(un)} fragmentos)\n", encoding="utf-8")
    (salida / "HUELLA_gold.txt").write_text(f"{hashlib.sha256(ruta.read_bytes()).hexdigest()}  {nombre}  ({'COMPLETO' if informe['completo'] else 'PROVISIONAL' if informe['provisional'] else 'PARCIAL'})\n", encoding="utf-8")
    return ruta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("usuarios", "entregas", "gold-privado", "paquetes", "lista", "salida"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--adjudicacion", action="append", default=[], metavar="CODIGO=RUTA", help="CSV rellenado por un adjudicador (repetible)")
    ap.add_argument("--provisional", action="store_true", help="plan B: cierra lo que se pueda (la pareja coincide) aunque falten adjudicaciones, marcando cada fragmento")
    ap.add_argument("--permitir-lista-parcial", action="store_true", help="solo para pruebas: deja pasar fragmentos fuera de la lista de adjudicación")
    ap.add_argument("--derivados", type=Path)
    ap.add_argument("--registro-accesos", type=Path)
    a = ap.parse_args(argv)
    if a.registro_accesos:
        guard.RUTA_LOG = a.registro_accesos
    usuarios = json.loads(a.usuarios.read_text(encoding="utf-8"))
    if sorted(usuarios) != sorted(CODIGOS):
        ap.error("el mapa debe tener los cuatro códigos")
    rutas = {}
    for x in a.adjudicacion:
        c, _, r = x.partition("=")
        if c not in CODIGOS or not r:
            ap.error(f"--adjudicacion debe ser CODIGO=RUTA con un código A1 a A4: {x}")
        rutas[c] = Path(r)
    guard.autorizar_test("gold: integración del gold final (exports de los anotadores y adjudicaciones; conteos por pantalla; sin etiquetas ni texto en pantalla)", PROPOSITO)
    filas = list(csv.DictReader(open(a.gold_privado / "manifest_gold.csv", encoding="utf-8-sig", newline="")))
    lista = list(csv.DictReader(open(a.lista, encoding="utf-8-sig", newline="")))
    n2f = {f["nombre_opaco"]: f["frag_id"] for f in filas}
    registros = {}
    for c in CODIGOS:
        ruta, _ = _zip_de(a.entregas, usuarios[c], c, a.derivados or (a.entregas.parent / "derivados"))
        if ruta is None:
            raise AcuerdoInvalido(f"falta el export de {c}")
        docs = a.paquetes / f"paquete_gold_{usuarios[c]}" / "documentos"
        registros[c] = leer_export(ruta, usuarios[c], n2f, lambda n, d=docs: (d / n).read_text(encoding="utf-8"))
    adjudicaciones, errores = {}, []
    for c, ruta in rutas.items():
        esperados = {x["nombre_opaco"] for x in lista if x["adjudica"] == c}
        res, err = votos_de_adjudicacion(ruta, esperados, "gold_acuerdo")
        adjudicaciones.update(res)
        errores += [f"{c}: {e}" for e in err]
    gold, informe, pend = integrar(registros, filas, lista, adjudicaciones, errores, a.provisional, exigir_todos=not a.permitir_lista_parcial)
    ruta = escribir(a.salida, gold, informe, pend)
    print(json.dumps({k: informe[k] for k in ("fragmentos_del_gold", "fragmentos_en_el_gold", "pendientes", "completo", "provisional", "por_estado", "adjudicacion", "anotaciones_excluidas")}, ensure_ascii=False, indent=1))
    print("archivo:", ruta.name)
    ex = informe["excluidos_de_la_evaluacion_principal"]
    print(json.dumps({"excluidos_de_la_evaluacion_principal": {k: v for k, v in ex.items() if k != "frag_ids"}, "si_sin_tipo_con_mayoria": informe["si_sin_tipo_con_mayoria"]}, ensure_ascii=False, indent=1))
    if ex["supera_el_5_por_ciento"]:
        print(f"AVISO: {ex['sin_mayoria_en_es_obligacion']} fragmentos ({100 * ex['proporcion_del_gold']:.1f} % del gold) quedaron sin mayoría en es_obligacion y se excluyen de la evaluación principal: superan el 5 %. "
              "Consultar con el tutor ANTES de congelar el gold.", file=sys.stderr)
    return 0 if informe["completo"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (AcuerdoInvalido, AdjudicacionInvalida, IntegracionInvalida) as e:
        print("INTEGRACIÓN NO REALIZADA:", e, file=sys.stderr)
        sys.exit(2)
