"""Revisión jurídica independiente de los 54 fragmentos no unánimes: recepción, validación de formato y análisis secundario y descriptivo (2026-11-24).

Método fijado ANTES de recibir la plantilla en `docs/decisiones/plan_analisis_estadistico.md` (historial, 2026-11-24 18:10) y en su bitácora.

  recibir      guarda el archivo devuelto SIN modificarlo (copia de bytes) con su SHA-256 y la hora, y valida SOLO el formato (cabecera de la plantilla, los 54 documentos, valores de la guía v2.3). Reporta
               los errores; no corrige ninguna decisión del revisor. No abre el guardián.
  analizar     (propósito `analisis_post_eval` de `src.guard`; solo etiquetas) une la revisión con la clave privada y calcula, por eje (es_obligacion; tipo y destinatario cuando el revisor, el gold principal y la
               adjudicación experta marcan «sí»): el acuerdo observado del revisor frente al gold principal y frente a la adjudicación experta, y en cuántos de los 54 coincide con el principal, con la experta,
               con ambos y con ninguno. No se reporta κ en el paper; el κ de Cohen de es_obligacion sobre los 54, solo para la tesis, lleva la advertencia: los 54 son un subconjunto seleccionado por la presencia de
               desacuerdo y ese κ no es comparable con el del conjunto completo. No cambia el gold, no recalcula las métricas principales ni los diez contrastes, y la etiqueta del revisor no es una referencia.
               Por pantalla y en el JSON solo conteos (ni nombres de documento ni frag_id).

Uso:  python -m src.evaluacion.revision_independiente recibir --archivo CSV --paquete CARPETA_DEL_PAQUETE
      python -m src.evaluacion.revision_independiente analizar --recibido CSV_RECIBIDO --clave CLAVE --gold-final G --gold-experto GE --salida DIR
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

from .. import guard
from ..eval.metricas_aprobado import normalizar
from . import evaluacion_final as ef

PROPOSITO = "analisis_post_eval"
CABECERA = ["nombre_documento", "es_obligacion", "subtipo_no_obligacion", "tipo", "destinatario", "observaciones"]
TIPOS = {"mandato", "prohibicion", "habilitacion"}
DESTINATARIOS = {"operador", "regulador", "usuario_final"}


VALORES = {1: {"si", "no"}, 2: {"constitutiva"}, 3: TIPOS, 4: DESTINATARIOS}                  # columnas de la plantilla (1 = es_obligacion ... 4 = destinatario) y sus valores de la guía v2.3


def _sin_tildes(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def _clave(s: str) -> str:
    return _sin_tildes(s.strip()).casefold()


def normalizar_formato(contenido: bytes, nombres_validos: set[str]) -> tuple[str, list[str]]:
    """Normalización de formato PERMITIDA (registrada el 2026-11-24 18:37): codificación (UTF-8 con o sin BOM, ANSI/cp1252), separador (coma o punto y coma), espacios, y mayúsculas y tildes en los valores de la guía.
    Devuelve (texto normalizado en UTF-8 con coma, lista de cambios para el DIFF). NO cambia ninguna decisión: un valor que no se pueda mapear a un valor de la guía sin interpretar queda tal cual y lo reporta
    `validar_formato` como error. La columna de observaciones no se toca."""
    cambios: list[str] = []
    try:
        texto = contenido.decode("utf-8-sig")
        if contenido.startswith(b"\xef\xbb\xbf"):
            cambios.append("codificación: UTF-8 con BOM -> UTF-8 sin BOM")
    except UnicodeDecodeError:
        texto = contenido.decode("cp1252", errors="replace")
        cambios.append("codificación: ANSI (cp1252) -> UTF-8")
    lineas = texto.splitlines()
    if not lineas:
        return "", cambios
    sep = ";" if lineas[0].count(";") > lineas[0].count(",") else ","
    if sep != ",":
        cambios.append("separador: punto y coma -> coma")
    filas = [list(f) for f in csv.reader(io.StringIO(texto), delimiter=sep)]
    validos_clave = {_clave(n): n for n in nombres_validos}
    for i, f in enumerate(filas):
        if i == 0:
            nuevas = []
            for j, c in enumerate(f):
                nueva = CABECERA[j] if j < len(CABECERA) and _clave(c) == _clave(CABECERA[j]) else c
                if nueva != c:
                    cambios.append(f"fila 1, columna {j + 1}: cabecera {c!r} -> {nueva!r}")
                nuevas.append(nueva)
            filas[i] = nuevas
            continue
        if not any(c.strip() for c in f):
            continue
        for j, c in enumerate(f[:5]):
            if j == 0:
                nueva = validos_clave.get(_clave(c), c.strip()) if c.strip() else c
            elif j in VALORES:
                k = _clave(c)
                nueva = k if (k in VALORES[j] or k == "") else c
            else:
                nueva = c
            if nueva != c:
                cambios.append(f"fila {i + 1}, columna {CABECERA[j]}: {c!r} -> {nueva!r}")
            f[j] = nueva
    salida = io.StringIO()
    csv.writer(salida, lineterminator="\n").writerows(filas)
    return salida.getvalue(), cambios


def validar_formato(contenido: bytes, nombres_validos: set[str]) -> dict:
    """Solo el formato; devuelve {ok, errores (sin valores de etiquetas), filas, documentos}. No corrige nada."""
    errores: list[str] = []
    try:
        texto = contenido.decode("utf-8-sig")
    except UnicodeDecodeError:
        return {"ok": False, "errores": ["el archivo no es UTF-8"], "filas": 0, "documentos": 0, "por_documento": {}}
    sep = ";" if texto.splitlines()[0].count(";") > texto.splitlines()[0].count(",") else ","
    if sep != ",":
        errores.append("el separador no es la coma")
    lector = csv.reader(io.StringIO(texto), delimiter=sep)
    filas = list(lector)
    if not filas or [c.strip() for c in filas[0]] != CABECERA:
        errores.append("la cabecera no es la de la plantilla")
        return {"ok": False, "errores": errores, "filas": max(len(filas) - 1, 0), "documentos": 0, "por_documento": {}}
    por_doc: dict[str, list[list[str]]] = {}
    for i, f in enumerate(filas[1:], start=2):
        if not any(c.strip() for c in f):
            continue
        if len(f) != len(CABECERA):
            errores.append(f"fila {i}: número de columnas distinto del de la cabecera")
            continue
        nombre = f[0].strip()
        if nombre not in nombres_validos:
            errores.append(f"fila {i}: nombre de documento que no pertenece al paquete")
            continue
        por_doc.setdefault(nombre, []).append([c.strip() for c in f[1:5]])
    faltan = nombres_validos - set(por_doc)
    if faltan:
        errores.append(f"faltan {len(faltan)} documentos")
    for nombre, rs in por_doc.items():
        es = {r[0] for r in rs}
        if len(es) != 1 or not es <= {"si", "no"}:
            errores.append(f"{nombre}: es_obligacion ausente, distinto entre filas o fuera de si/no")
            continue
        for _, sub, tipo, dest in rs:
            if sub not in ("", "constitutiva"):
                errores.append(f"{nombre}: subtipo no permitido")
            if sub and es != {"no"}:
                errores.append(f"{nombre}: subtipo con es_obligacion = si")
            if tipo and tipo not in TIPOS:
                errores.append(f"{nombre}: tipo no permitido")
            if dest and dest not in DESTINATARIOS:
                errores.append(f"{nombre}: destinatario no permitido")
            if dest and not tipo:
                errores.append(f"{nombre}: destinatario sin tipo")
        con_tipo = [r for r in rs if r[2]]
        if es == {"si"} and not con_tipo:
            errores.append(f"{nombre}: «si» sin ningún tipo")
        if es == {"no"} and con_tipo:
            errores.append(f"{nombre}: «no» con tipo")
    return {"ok": not errores, "errores": errores, "filas": sum(len(v) for v in por_doc.values()), "documentos": len(por_doc), "por_documento": {k: v for k, v in por_doc.items()}}


def decision_de(rs: list[list[str]]) -> dict:
    """Decisión en el formato del gold a partir de las filas de un documento (es, subtipo, tipo, destinatario)."""
    if rs[0][0] == "no":
        return {"es_obligacion": "no", "pares": []}
    return {"es_obligacion": "si", "pares": [{"tipo": r[2], "destinatario": r[3] or None} for r in rs if r[2]]}


def recibir(archivo: Path, paquete: Path, salida: Path | None = None) -> dict:
    """Guarda el original SIN modificarlo (con su SHA-256 y la hora), lo normaliza solo en el formato (con DIFF) y valida el formato del normalizado. No corrige ninguna decisión."""
    datos = Path(archivo).read_bytes()
    nombres = {p.name for p in (Path(paquete) / "documentos").iterdir()}
    destino_dir = Path(salida) if salida else Path(paquete) / "recibido"
    destino_dir.mkdir(parents=True, exist_ok=True)
    ahora = datetime.now()
    marca = ahora.strftime("%Y%m%d_%H%M%S")
    sha = hashlib.sha256(datos).hexdigest()
    copia = destino_dir / f"revision_independiente_recibida_{marca}.csv"
    copia.write_bytes(datos)                                              # el original, copia de bytes, sin modificar
    texto, cambios = normalizar_formato(datos, nombres)
    normalizado = destino_dir / f"revision_independiente_normalizada_{marca}.csv"
    normalizado.write_bytes(texto.encode("utf-8"))
    (destino_dir / f"DIFF_normalizacion_{marca}.txt").write_text(("\n".join(cambios) + "\n") if cambios else "(sin cambios de formato)\n", encoding="utf-8")
    v = validar_formato(texto.encode("utf-8"), nombres)
    recibo = {"archivo_original": str(archivo), "copia_del_original": str(copia), "sha256_original": sha, "bytes": len(datos), "hora_de_recepcion": ahora.strftime("%Y-%m-%d %H:%M:%S"),
              "copia_normalizada": str(normalizado), "sha256_normalizado": hashlib.sha256(texto.encode("utf-8")).hexdigest(), "cambios_de_formato": len(cambios),
              "formato_ok": v["ok"], "filas": v["filas"], "documentos": v["documentos"], "errores_de_formato": v["errores"]}
    (destino_dir / "RECIBO.json").write_text(json.dumps(recibo, ensure_ascii=False, indent=1), encoding="utf-8")
    return recibo


def _coincide_es(a: dict, b: dict) -> bool:
    return a["es"] == b["es"]


def analizar_decisiones(revision: dict, principal: dict, experto: dict) -> dict:
    """`revision`, `principal` y `experto`: {id: decisión}; mismos ids. Solo conteos."""
    ids = sorted(revision)
    R = {i: normalizar(revision[i]) for i in ids}
    P = {i: normalizar(principal[i], gold=True) for i in ids}
    E = {i: normalizar(experto[i], gold=True) for i in ids}
    out = {"n": len(ids), "ejes": {}}
    es_p = {i: R[i]["es"] == P[i]["es"] for i in ids}
    es_e = {i: R[i]["es"] == E[i]["es"] for i in ids}
    out["ejes"]["es_obligacion"] = _resumen(ids, es_p, es_e)
    todos_si = [i for i in ids if R[i]["es"] == P[i]["es"] == E[i]["es"] == "si" and not P[i].get("sin_tipo") and not E[i].get("sin_tipo")]
    for eje, campo in (("tipo", "tipos"), ("destinatario", "destinatarios")):
        usar = [i for i in todos_si if not (eje == "destinatario" and (P[i].get("sin_destinatario") or E[i].get("sin_destinatario")))]
        out["ejes"][eje] = _resumen(usar, {i: R[i][campo] == P[i][campo] for i in usar}, {i: R[i][campo] == E[i][campo] for i in usar}, universo="los fragmentos en que el revisor, el gold principal y la adjudicación experta marcan «sí»")
    # advertencia y κ de Cohen solo para la tesis (es_obligacion sobre los 54)
    out["kappa_cohen_es_obligacion_solo_tesis"] = {"frente_al_gold_principal": _kappa([R[i]["es"] for i in ids], [P[i]["es"] for i in ids]), "frente_a_la_adjudicacion_experta": _kappa([R[i]["es"] for i in ids], [E[i]["es"] for i in ids]),
                                                   "advertencia": "los 54 son un subconjunto seleccionado por la presencia de desacuerdo; este κ no es comparable con el del conjunto completo y no se reporta en el paper"}
    out["acuerdo_adjudicacion_experta_frente_al_gold_principal_es_obligacion"] = {"coinciden": sum(1 for i in ids if E[i]["es"] == P[i]["es"]), "n": len(ids)}
    return out


def _resumen(ids, con_principal, con_experta, universo: str = "los 54 fragmentos") -> dict:
    n = len(ids)
    p = sum(1 for i in ids if con_principal[i])
    e = sum(1 for i in ids if con_experta[i])
    ambos = sum(1 for i in ids if con_principal[i] and con_experta[i])
    ninguno = sum(1 for i in ids if not con_principal[i] and not con_experta[i])
    solo_p = sum(1 for i in ids if con_principal[i] and not con_experta[i])
    solo_e = sum(1 for i in ids if con_experta[i] and not con_principal[i])
    return {"universo": universo, "n": n, "acuerdo_observado_frente_al_gold_principal": {"coinciden": p, "n": n, "proporcion": round(p / n, 4) if n else None},
            "acuerdo_observado_frente_a_la_adjudicacion_experta": {"coinciden": e, "n": n, "proporcion": round(e / n, 4) if n else None},
            "coincide_con_ambos": ambos, "coincide_solo_con_el_gold_principal": solo_p, "coincide_solo_con_la_adjudicacion_experta": solo_e, "coincide_con_ninguno": ninguno}


def _kappa(a, b) -> float | None:
    n = len(a)
    if not n:
        return None
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return None if pe == 1 else round((po - pe) / (1 - pe), 4)


def analizar(recibido: Path, clave: Path, gold_final: Path, gold_experto: Path, salida: Path) -> dict:
    guard.autorizar_test("revisión jurídica independiente de los 54 fragmentos no unánimes: unión con la clave y concordancia por eje con el gold principal y con la adjudicación experta (secundario y descriptivo): solo etiquetas; sin texto, sin API", PROPOSITO, gold=True)
    nombre_a_frag = json.loads(Path(clave).read_text(encoding="utf-8"))["nombre_a_frag_id"]
    texto, _ = normalizar_formato(Path(recibido).read_bytes(), set(nombre_a_frag))
    v = validar_formato(texto.encode("utf-8"), set(nombre_a_frag))
    if not v["ok"]:
        raise ef.EvaluacionNoAutorizada(f"el archivo recibido tiene errores de formato ({len(v['errores'])}): no se analiza; se reportan a la autora")
    revision = {nombre_a_frag[n]: decision_de(rs) for n, rs in v["por_documento"].items()}
    g, _ = ef._leer_gold(gold_final)
    e, _ = ef._leer_gold(gold_experto)
    res = analizar_decisiones(revision, {i: g[i] for i in revision}, {i: e[i] for i in revision})
    res["sha256_del_archivo_recibido"] = hashlib.sha256(Path(recibido).read_bytes()).hexdigest()
    res["nota"] = "secundario y descriptivo; no modifica el gold congelado; la etiqueta del revisor no es una referencia; solo conteos"
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    (salida / "revision_independiente.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recibir")
    r.add_argument("--archivo", type=Path, required=True)
    r.add_argument("--paquete", type=Path, required=True)
    a = sub.add_parser("analizar")
    for k in ("recibido", "clave", "gold-final", "gold-experto", "salida"):
        a.add_argument(f"--{k}", type=Path, required=True)
    x = ap.parse_args(argv)
    try:
        if x.cmd == "recibir":
            rec = recibir(x.archivo, x.paquete)
            print(json.dumps({k: rec[k] for k in ("sha256_original", "sha256_normalizado", "hora_de_recepcion", "cambios_de_formato", "formato_ok", "filas", "documentos", "errores_de_formato")}, ensure_ascii=False))
            return 0 if rec["formato_ok"] else 1
        res = analizar(x.recibido, x.clave, x.gold_final, x.gold_experto, x.salida)
    except (ef.EvaluacionNoAutorizada, guard.TestAccessError) as e:
        print("NO CALCULADO:", e, file=sys.stderr)
        return 2
    print(json.dumps({"n": res["n"], **{eje: {"principal": v["acuerdo_observado_frente_al_gold_principal"]["coinciden"], "experta": v["acuerdo_observado_frente_a_la_adjudicacion_experta"]["coinciden"], "n": v["n"], "ambos": v["coincide_con_ambos"], "ninguno": v["coincide_con_ninguno"]} for eje, v in res["ejes"].items()}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
