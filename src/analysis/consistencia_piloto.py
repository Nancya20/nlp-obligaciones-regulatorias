"""Consistencia de las anotaciones del piloto con el esquema aprobado: lista TODAS las violaciones (no solo la primera) de las cuatro entregas, por código, fragmento y regla.

El importador (`src/importacion/inception_xmi.py`) se detiene en la primera violación de cada entrega. Esta herramienta recorre todos los documentos terminados de cada anotador, evalúa las mismas reglas de consistencia
entre `es_obligacion`, `subtipo_no_obligacion` y los pares (tipo, destinatario) y deja una fila por violación. **No cambia el importador, no corrige nada y no calcula ningún acuerdo.**

Salida (decisión de la investigadora, 2026-11-11): `violaciones.csv` FUERA del repositorio, con código, `frag_id`, regla y su clase; sin valores de etiquetas ni texto. Por pantalla, solo el resumen (cuántas violaciones por código y por regla).
Cada regla se clasifica en (a) resoluble de forma determinista sin cambiar la decisión del anotador, o (b) ambigua, que requiere al anotador (ver `REGLAS`). Las reglas (a) R4, R5 y R7 fueron APROBADAS el 2026-11-11 (`plan_analisis_estadistico.md`, sección 10) y se aplican antes de evaluar las (b); aquí solo se listan, no se aplican. Un par con tipo y destinatario vacío es válido.
Acceso registrado por `src.guard` con el propósito `piloto_acuerdo`. Admin queda excluido (`recepcion_piloto._extraer`).

Uso:  python -m src.analysis.consistencia_piloto --usuarios usuarios_A1_A4.json --entregas entregas_recibidas --manifest-opaco manifest_opaco.csv --documentos para_subir --salida analisis [--registro-accesos reports/test_access.log]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

from .. import guard
from ..importacion.inception_xmi import (CONFIG_APROBADA, ESTADO_TERMINADO, _estados_del_proyecto, _leer_cas, _localizar, _tipo_por_sufijo, _uno, cargar_manifest)
from .recepcion_piloto import CODIGOS, _extraer, _ruta_entrega, cargar_manifest_opaco

PROPOSITO = "piloto_acuerdo"

# id -> (clase, regla violada, resolución propuesta para las de clase a / qué pide al anotador las de clase b)
REGLAS: dict[str, dict] = {
    "R0": {"clase": "b", "regla": "el texto del CAS no coincide con el del fragmento original", "resolucion": "El documento exportado no es el que se envió: reexportar sin modificar el texto del documento.",
           "mensaje": "el texto del documento exportado no coincide con el original: reexporta sin modificar el texto del documento."},
    "R1": {"clase": "b", "regla": "hay pares (tipo, destinatario) pero no hay es_obligacion", "resolucion": "Marcar es_obligacion (sí/no) en el fragmento.",
           "mensaje": "hay pares (tipo, destinatario) pero falta marcar es_obligacion: marca es_obligacion en el fragmento."},
    "R2": {"clase": "b", "regla": "más de una anotación de es_obligacion en el mismo fragmento", "resolucion": "Dejar una sola anotación de es_obligacion en el fragmento.",
           "mensaje": "hay más de una anotación de es_obligacion en el fragmento: deja una sola."},
    "R3": {"clase": "b", "regla": "es_obligacion con un valor que no es sí ni no", "resolucion": "Elegir sí o no.",
           "mensaje": "el valor de es_obligacion no es sí ni no: elige uno de los dos."},
    "R4": {"clase": "a", "regla": "subtipo_no_obligacion marcado con es_obligacion = sí", "resolucion": "Se ignora el subtipo (es_obligacion = sí se conserva tal cual); el subtipo es opcional, solo aplica a no y no entra al κ."},
    "R5": {"clase": "a", "regla": "par con tipo y destinatario vacíos", "resolucion": "Se descarta el par vacío; las demás decisiones del anotador no cambian."},
    "R6": {"clase": "b", "regla": "par con destinatario pero sin tipo", "resolucion": "Completar el tipo del par (o borrar el par si no corresponde).",
           "mensaje": "hay un par con destinatario pero sin tipo: completa el tipo del par o borra el par si no corresponde."},
    "R7": {"clase": "a", "regla": "pares repetidos (mismo tipo y destinatario)", "resolucion": "Se colapsan los pares idénticos en uno; el conjunto de pares no cambia."},
    "R8": {"clase": "b", "regla": "es_obligacion = sí sin ningún par (tipo, destinatario) con tipo", "resolucion": "Agregar el par (tipo y destinatario) o cambiar es_obligacion a no.",
           "mensaje": "las marcas de es_obligacion y de los pares (tipo, destinatario) de este fragmento no son coherentes entre sí. Regla: si es_obligacion = sí, debe haber al menos un par con tipo; si es_obligacion = no, no debe haber pares con tipo. Revisa el fragmento y deja ambas cosas coherentes con tu criterio."},
    "R9": {"clase": "b", "regla": "es_obligacion = no con pares que tienen tipo", "resolucion": "Quitar los pares o cambiar es_obligacion a sí.",
           "mensaje": "las marcas de es_obligacion y de los pares (tipo, destinatario) de este fragmento no son coherentes entre sí. Regla: si es_obligacion = sí, debe haber al menos un par con tipo; si es_obligacion = no, no debe haber pares con tipo. Revisa el fragmento y deja ambas cosas coherentes con tu criterio."},
}


def evaluar(es_obligacion: list, subtipo: str | None, pares: list[tuple], hay_extraccion: bool = True) -> list[str]:
    """Reglas violadas por un CAS. `es_obligacion`: valores de es_obligacion de cada extracción; `pares`: (tipo, destinatario) de cada clasificación (None si está vacío). No lee texto ni se queda con valores."""
    out: list[str] = []
    if not es_obligacion:
        return ["R1"] if pares else []
    if len(es_obligacion) > 1:
        return ["R2"]
    e = es_obligacion[0]
    if e is None:
        return []                                                    # capa creada sin marcar: sin anotar (el importador la trata así)
    if e not in ("si", "no"):
        return ["R3"]
    if subtipo is not None and e == "si":
        out.append("R4")
    con_tipo = []
    for tipo, dest in pares:
        if tipo is None and dest is None:
            if "R5" not in out:
                out.append("R5")
        elif tipo is None:
            if "R6" not in out:
                out.append("R6")
        else:
            con_tipo.append((tipo, dest))
    if len(set(con_tipo)) != len(con_tipo):
        out.append("R7")
    if e == "si" and not con_tipo and "R6" not in out:
        out.append("R8")
    if e == "no" and con_tipo:
        out.append("R9")
    return out


def violaciones_entrega(zip_ruta: Path, usuario: str, manifest_opaco: Path, documentos: Path) -> tuple[list[dict], int]:
    """([{frag_id, regla}], n_documentos_revisados) de un export con un solo usuario (admin excluido). Solo documentos terminados (FINISHED), como el importador."""
    nombre_a_frag = cargar_manifest_opaco(manifest_opaco)
    cfg = CONFIG_APROBADA
    filas: list[dict] = []
    revisados = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _extraer(zip_ruta, tmp)
        man = tmp / "manifest_importacion.csv"
        with man.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frag_id", "nombre_documento"])
            w.writerows((frag, nombre) for nombre, frag in nombre_a_frag.items())
        manifest = cargar_manifest(man)
        estados = _estados_del_proyecto(tmp)
        for doc, user, ruta in _localizar(tmp):
            if estados is not None and estados.get((doc, user)) != ESTADO_TERMINADO:
                continue
            frag_id = manifest[doc]["frag_id"]
            cas = _leer_cas(ruta, None)
            revisados += 1
            texto = (Path(documentos) / doc).read_text(encoding="utf-8")
            if cas.sofa_string != texto:
                filas.append({"frag_id": frag_id, "regla": "R0"})
                continue
            ts = cas.typesystem
            ext = list(cas.select(_tipo_por_sufijo(ts, cfg.capa_extraccion)))
            pares = [(_uno(f, cfg.f_tipo), _uno(f, cfg.f_destinatario)) for f in cas.select(_tipo_por_sufijo(ts, cfg.capa_clasificacion))]
            valores = [_uno(e, cfg.f_es_obligacion) for e in ext]
            subtipo = _uno(ext[0], cfg.f_subtipo) if len(ext) == 1 else None
            for regla in evaluar(valores, subtipo, pares):
                filas.append({"frag_id": frag_id, "regla": regla})
    return filas, revisados


def resumen(filas: list[dict]) -> dict:
    """Cuántas violaciones por código y por regla (solo conteos)."""
    return {"por_codigo": dict(sorted(Counter(f["codigo"] for f in filas).items())),
            "por_regla": dict(sorted(Counter(f["regla"] for f in filas).items())),
            "por_codigo_y_regla": {c: dict(sorted(Counter(f["regla"] for f in filas if f["codigo"] == c).items())) for c in sorted({f["codigo"] for f in filas})},
            "fragmentos_distintos": len({f["frag_id"] for f in filas}),
            "violaciones_clase_b": sum(1 for f in filas if REGLAS[f["regla"]]["clase"] == "b"), "violaciones_clase_a": sum(1 for f in filas if REGLAS[f["regla"]]["clase"] == "a")}


def escribir_csv(filas: list[dict], ruta: Path) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["codigo", "frag_id", "regla_id", "regla_violada", "clase"])
        for r in sorted(filas, key=lambda r: (r["codigo"], r["frag_id"], r["regla"])):
            w.writerow([r["codigo"], r["frag_id"], r["regla"], REGLAS[r["regla"]]["regla"], REGLAS[r["regla"]]["clase"]])


PLAZO_RONDA_2 = "sábado 14 de noviembre a mediodía"
ACLARACION = ("Aclaración general (igual para los cuatro anotadores): es_obligacion = sí incluye los tres tipos, mandato, prohibición y habilitación. Con es_obligacion = sí se exige al menos un par (tipo, destinatario) con tipo; "
              "con es_obligacion = no no debe haber pares con tipo. El destinatario de un par puede quedar vacío; un par con destinatario pero sin tipo no es válido.")


def nombres_opacos(manifest_opaco: Path) -> dict[str, str]:
    """{frag_id interno: nombre de documento que ve el anotador (frag_xxxxxxxxxx.txt)}, del manifiesto opaco privado."""
    return {frag: nombre for nombre, frag in cargar_manifest_opaco(manifest_opaco).items()}


def mensajes_por_codigo(filas: list[dict], nombres: dict[str, str], plazo: str = PLAZO_RONDA_2, ronda: int = 1) -> dict[str, str]:
    """Un mensaje por anotador con los documentos de clase (b) y la regla, sin mostrar etiquetas propias ni ajenas.
    Los documentos van por su NOMBRE (`frag_xxxxxxxxxx.txt`, el que ve el anotador en INCEpTION), nunca por el identificador interno (`tel-…:NNNNN`, privado): `nombres` es obligatorio
    (ver `nombres_opacos`) y si falta alguno se lanza ValueError en lugar de mostrar el identificador interno. `ronda=2` ajusta el saludo."""
    sin_nombre = sorted({f["frag_id"] for f in filas if f["frag_id"] not in nombres})
    if sin_nombre:
        raise ValueError(f"{len(sin_nombre)} identificador(es) sin nombre de documento en el manifiesto opaco: no se genera el mensaje con identificadores internos")
    out = {}
    for cod in CODIGOS:
        mias = [f for f in filas if f["codigo"] == cod and REGLAS[f["regla"]]["clase"] == "b"]
        if not mias:
            continue
        por_frag: dict[str, list[str]] = {}
        for f in mias:
            por_frag.setdefault(nombres[f["frag_id"]], []).append(f["regla"])
        # el mensaje usa la regla en forma NEUTRA: no dice qué marcó el anotador (ni propio ni ajeno)
        lineas = [f"- {frag}: {' '.join(dict.fromkeys(REGLAS[r]['mensaje'] for r in sorted(set(rs))))}" for frag, rs in sorted(por_frag.items())]
        saludo = f"Hola. Al revisar tu entrega del piloto ({cod})" if ronda == 1 else f"Hola. Gracias por tu entrega número {ronda} del piloto ({cod}). Al revisarla"
        out[cod] = (f"{saludo} encontramos {len(por_frag)} fragmento(s) cuyas anotaciones no cumplen una regla de consistencia del esquema; "
                    "el sistema no puede usarlos como están.\n\n"
                    + ACLARACION + "\n\nPor favor:\n\n"
                    "1. Corrige SOLO estos fragmentos en INCEpTION (no toques los demás), según la regla indicada. La decisión sobre qué etiqueta corresponde es tuya; no te decimos cuál elegir.\n"
                    "2. Cuando termines, marca de nuevo esos documentos como terminados (FINISHED).\n"
                    f"3. Reexporta el proyecto completo con «Export backup archive» y envía el ZIP tal cual, sin abrirlo, renombrarlo ni recomprimirlo. Plazo: hasta el {plazo}.\n\n"
                    "Documentos y regla:\n" + "\n".join(lineas) + "\n")
    return out


def leer_csv(ruta: Path) -> list[dict]:
    """Filas de `violaciones.csv` ya generado (sin volver a leer anotaciones)."""
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        return [{"codigo": r["codigo"], "frag_id": r["frag_id"], "regla": r["regla_id"]} for r in csv.DictReader(f)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mensajes-desde-csv", type=Path, help="regenera solo los mensajes a partir de un violaciones.csv ya generado (no lee anotaciones ni usa guard); requiere --manifest-opaco")
    ap.add_argument("--ronda", type=int, default=1, help="número de ronda para el saludo del mensaje (1 por defecto)")
    ap.add_argument("--usuarios", type=Path)
    ap.add_argument("--entregas", type=Path)
    ap.add_argument("--manifest-opaco", type=Path)
    ap.add_argument("--documentos", type=Path)
    ap.add_argument("--salida", type=Path, required=True, help="carpeta FUERA del repositorio (violaciones.csv y mensajes_anotadores/)")
    ap.add_argument("--registro-accesos", type=Path, help="reports/test_access.log del repositorio principal")
    a = ap.parse_args(argv)
    if a.mensajes_desde_csv:
        if not a.manifest_opaco:
            ap.error("--mensajes-desde-csv requiere --manifest-opaco: los mensajes usan los nombres de documento, no los identificadores internos")
        filas = leer_csv(a.mensajes_desde_csv)
        msgs = mensajes_por_codigo(filas, nombres_opacos(a.manifest_opaco), ronda=a.ronda)
        carpeta = a.salida / "mensajes_anotadores"
        carpeta.mkdir(parents=True, exist_ok=True)
        for cod, texto in msgs.items():
            (carpeta / f"mensaje_{cod}.txt").write_text(texto, encoding="utf-8")
        print(json.dumps({"mensajes_regenerados": sorted(msgs)}, ensure_ascii=False))
        return 0
    if not (a.usuarios and a.entregas and a.manifest_opaco and a.documentos):
        ap.error("faltan --usuarios, --entregas, --manifest-opaco y --documentos (o use --mensajes-desde-csv)")
    if a.registro_accesos:
        guard.RUTA_LOG = a.registro_accesos
    usuarios = json.loads(a.usuarios.read_text(encoding="utf-8"))
    guard.autorizar_test("piloto: consistencia de las anotaciones de los cuatro anotadores (lista de violaciones por codigo, fragmento y regla); sin etiquetas ni texto en pantalla", PROPOSITO)
    filas: list[dict] = []
    revisados: dict[str, int] = {}
    for cod in CODIGOS:
        ruta = _ruta_entrega(a.entregas, usuarios[cod])
        vs, n = violaciones_entrega(ruta, usuarios[cod], a.manifest_opaco, a.documentos)
        revisados[cod] = n
        filas += [{"codigo": cod, **v} for v in vs]
    escribir_csv(filas, a.salida / "violaciones.csv")
    carpeta = a.salida / "mensajes_anotadores"
    carpeta.mkdir(parents=True, exist_ok=True)
    for cod, texto in mensajes_por_codigo(filas, nombres_opacos(a.manifest_opaco), ronda=a.ronda).items():
        (carpeta / f"mensaje_{cod}.txt").write_text(texto, encoding="utf-8")
    print(json.dumps({"documentos_revisados": revisados, **resumen(filas)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
