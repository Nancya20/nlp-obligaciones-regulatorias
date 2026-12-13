"""Respaldo de los pares (tipo, vacío) del gold: SOLO CONTEOS (V16b, verificación 10 pedida por la investigadora el 2026-11-25).

El gold se forma votando cada eje por separado (`src.analysis.integracion_gold.mayoria`): un tipo entra con al menos 2 votos y, de sus pares (tipo, destinatario), entran los que tienen al menos 2 votos; si ninguno los tiene toma
los pares del adjudicador para ese tipo (desempate declarado) y, si el adjudicador no marcó ese tipo, queda el par (tipo, vacío): `destinatario_sin_mayoria` del informe de integración (7 casos). Esta herramienta cuenta, de esos casos,
en cuántos el par (tipo, vacío) lo marcó al menos una de las tres anotaciones y en cuántos no lo marcó ninguna. NO modifica el gold: vuelve a integrar en memoria con las mismas entradas y comprueba que reproduce el congelado.

Salida: solo conteos (sin texto, sin identificadores de fragmento ni de anotador). Propósito `analisis_post_eval` (solo etiquetas de los exports de los anotadores; el texto del paquete solo se usa dentro de `leer_export` para comprobar
que el CAS es el original, como en la integración, y no se imprime ni se guarda).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .. import guard
from ..analysis.acuerdo_gold import leer_export
from ..analysis.adjudicacion_gold import votos_de_adjudicacion
from ..analysis.control_gold import _zip_de
from ..analysis.integracion_gold import TIPOS, _tipos, integrar, mayoria, voto_de_adjudicacion, voto_de_registro
from ..analysis.recepcion_piloto import CODIGOS

PROPOSITO = "analisis_post_eval"


def casos_sin_mayoria_de_destinatario(votos: list, adj: tuple | None) -> list[dict]:
    """Para un fragmento con es_obligacion «sí» en el gold: los tipos ganadores cuyo par resulta (tipo, vacío) por no haber mayoría de destinatario ni pares propios del adjudicador, con `respaldado` = algún voto lo marcó."""
    votos_pares = [p for _, p in votos if p is not None]
    out = []
    for t in sorted(t for t in TIPOS if sum(t in _tipos(p) for p in votos_pares) >= 2):
        if any(par[0] == t and sum(par in q for q in votos_pares) >= 2 for p in votos_pares for par in p):
            continue
        if any(par[0] == t for par in (adj[1] if adj and adj[1] is not None else frozenset())):
            continue
        out.append({"tipo": t, "respaldado": any((t, None) in p for p in votos_pares)})
    return out


def contar(registros: dict, filas: list[dict], lista: list[dict], adjudicaciones: dict) -> dict:
    """Cuenta los casos y compara con la integración oficial (mismas entradas). Solo conteos."""
    en_lista = {x["frag_id"] for x in lista}
    casos, fragmentos = [], 0
    pares_total = pares_con_respaldo = 0
    excepciones: list[str] = []          # frag_id de los pares sin respaldo (solo identificadores)
    for f in sorted(filas, key=lambda r: r["frag_id"]):
        fid, nombre = f["frag_id"], f["nombre_opaco"]
        if fid not in en_lista or adjudicaciones.get(nombre) is None:
            continue
        a, b = f["pareja"].split("-")
        va, vb = voto_de_registro(registros.get(a, {}).get(fid)), voto_de_registro(registros.get(b, {}).get(fid))
        vc = voto_de_adjudicacion(adjudicaciones[nombre])
        d, _ = mayoria([va, vb, vc], vc)
        if d is None or d["es"] != "si" or d.get("sin_tipo"):
            continue
        c = casos_sin_mayoria_de_destinatario([va, vb, vc], vc)
        vp = [p for _, p in (va, vb, vc) if p is not None]
        for par in d["pares"]:
            pares_total += 1
            if any(par in q for q in vp):
                pares_con_respaldo += 1
            else:
                excepciones.append(fid)
        fragmentos += bool(c)
        casos += c
    gold, informe, _ = integrar(registros, filas, lista, adjudicaciones, [], False, True)
    return {"casos_de_destinatario_sin_mayoria_recontados": len(casos), "fragmentos_con_alguno": fragmentos,
            "casos_segun_el_informe_de_integracion": informe["adjudicacion"]["destinatario_sin_mayoria_registrado_con_el_del_adjudicador_o_vacio"],
            "par_tipo_vacio_marcado_por_al_menos_una_anotacion": sum(c["respaldado"] for c in casos),
            "par_tipo_vacio_que_no_marco_ninguna_anotacion": sum(not c["respaldado"] for c in casos),
            "pares_finales_del_gold": pares_total, "pares_finales_con_respaldo_en_al_menos_una_anotacion_original": pares_con_respaldo, "excepciones_sin_respaldo": sorted(set(excepciones)),
            "_gold_reintegrado": {g["frag_id"]: g["decision"] for g in gold}}


def _decisiones(ruta: Path) -> dict:
    d = json.loads(Path(ruta).read_text(encoding="utf-8"))
    filas = d["gold"] if isinstance(d, dict) and "gold" in d else d
    return {g["frag_id"]: g["decision"] for g in filas}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("usuarios", "entregas", "gold-privado", "paquetes", "lista", "gold-congelado", "salida"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--adjudicacion", action="append", default=[], metavar="CODIGO=RUTA")
    ap.add_argument("--derivados", type=Path)
    a = ap.parse_args(argv)
    usuarios = json.loads(a.usuarios.read_text(encoding="utf-8"))
    rutas = {}
    for x in a.adjudicacion:
        c, _, r = x.partition("=")
        if c not in CODIGOS or not r:
            ap.error(f"--adjudicacion debe ser CODIGO=RUTA con un código A1 a A4: {x}")
        rutas[c] = Path(r)
    guard.autorizar_test("gold: respaldo de los pares (tipo, vacío) del gold por los votos de los anotadores (solo conteos; sin texto ni identificadores)", PROPOSITO, gold=True)
    filas = list(csv.DictReader(open(a.gold_privado / "manifest_gold.csv", encoding="utf-8-sig", newline="")))
    lista = list(csv.DictReader(open(a.lista, encoding="utf-8-sig", newline="")))
    n2f = {f["nombre_opaco"]: f["frag_id"] for f in filas}
    registros = {}
    for c in CODIGOS:
        ruta, _ = _zip_de(a.entregas, usuarios[c], c, a.derivados or (a.entregas.parent / "derivados"))
        if ruta is None:
            raise SystemExit(f"falta el export de {c}")
        docs = a.paquetes / f"paquete_gold_{usuarios[c]}" / "documentos"
        registros[c] = leer_export(ruta, usuarios[c], n2f, lambda n, d=docs: (d / n).read_text(encoding="utf-8"))
    adjudicaciones = {}
    for c, ruta in rutas.items():
        esperados = {x["nombre_opaco"] for x in lista if x["adjudica"] == c}
        res, _ = votos_de_adjudicacion(ruta, esperados, PROPOSITO)
        adjudicaciones.update(res)
    r = contar(registros, filas, lista, adjudicaciones)
    r["el_gold_reintegrado_es_identico_al_congelado"] = r.pop("_gold_reintegrado") == _decisiones(a.gold_congelado)
    a.salida.mkdir(parents=True, exist_ok=True)
    (a.salida / "respaldo_pares_gold.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
