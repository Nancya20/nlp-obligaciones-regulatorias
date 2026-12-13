"""Gold del subconjunto POSTERIOR AL CORTE (31 fragmentos de 5 normas) por COINCIDENCIA DE LA PAREJA, por eje.

Regla (decisión de la investigadora, 2026-11-19, fijada ANTES de ver las etiquetas del lote; descriptiva; el piloto no tiene gold): por fragmento y por eje cuenta la etiqueta en la que la pareja COINCIDE; si no
coinciden en ese eje, el fragmento se excluye de ese eje y se reporta cuántos son. No hay adjudicación en este lote ni mayoría de tres.
  - Primero se aplica la consistencia a cada anotación por separado (la misma de la integración: R4, R5 y R7 se resuelven solas; R6 y R8 excluyen a esa anotación solo de tipo y destinatario; el resto de la clase (b), de todo).
  - `es_obligacion`: si las dos anotaciones votan y coinciden, esa es la etiqueta; si no, el fragmento se excluye (queda fuera del gold de este conjunto y se reporta).
  - `tipo` (solo con `es_obligacion` = sí): si las dos votan y coinciden en el conjunto de tipos, ese es el gold; si no, el fragmento cuenta en extracción y se excluye del eje tipo y del de destinatario (marca `sin_tipo`).
  - `destinatario` (descriptivo): si además coinciden en los pares (tipo, destinatario), esos son los pares del gold; si los tipos coinciden pero no los destinatarios, el fragmento cuenta en extracción y tipo y se excluye solo del
    eje destinatario (marca `sin_destinatario`, con destinatario vacío).
Salida (FUERA del repositorio): `gold_post_corte.json` (lista de {frag_id, doc_id, decision}, el formato de `evaluacion_final`), `informe_gold_post_corte.json` (solo conteos e identificadores internos) y `HUELLA_gold_post_corte.txt`.
Un export que llegó dentro de un CONTENEDOR de SeaDrive (`entrega-postcorte-<usuario>.zip` en la raíz, o un `project-postcorte_*.zip` dentro de una carpeta) se desempaqueta solo: el ZIP interno se extrae byte a byte a `--derivados`
(los originales no se tocan ni se reempaquetan).
Por pantalla, solo conteos. La corrida real exige aprobación previa de la investigadora y pasa por `src.guard` con el propósito `gold_acuerdo` (lee las anotaciones del lote).

Uso:  python -m src.analysis.gold_post_corte --usuarios usuarios_A1_A4.json --manifest manifest_post_corte.csv --paquetes post_corte/paquetes
          --export A1=RUTA.zip --export A2=RUTA.zip ... --salida SALIDA [--registro-accesos RUTA]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

from .. import guard
from .acuerdo_gold import diagnosticar_export, leer_export
from .control_gold import TOPE_ZIP_INTERNO, ContenedorInvalido, _leer_acotado
from .integracion_gold import voto_de_registro
from .recepcion_piloto import CODIGOS

PROPOSITO = "gold_acuerdo"
ORIGEN = "coincidencia de la pareja, por eje (regla del 2026-11-19; descriptivo)"


class GoldPostCorteInvalido(RuntimeError):
    pass


def _tipos(pares: frozenset) -> frozenset:
    return frozenset(t for t, _ in pares)


def construir(registros: dict[str, dict], filas: list[dict]) -> tuple[list[dict], dict]:
    """(gold, informe). `registros[código][frag_id]` es el registro de `leer_export`; `filas` el manifiesto del lote (frag_id, norma, pareja)."""
    gold: list[dict] = []
    excl_es: list[dict] = []
    sin_tipo: list[str] = []
    sin_dest: list[str] = []
    for f in sorted(filas, key=lambda r: r["frag_id"]):
        a, b = f["pareja"].split("-")
        (ea, pa), (eb, pb) = (voto_de_registro(registros.get(c, {}).get(f["frag_id"])) for c in (a, b))
        if ea is None or eb is None:
            excl_es.append({"frag_id": f["frag_id"], "motivo": "una de las dos anotaciones no vota en es_obligacion"})
            continue
        if ea != eb:
            excl_es.append({"frag_id": f["frag_id"], "motivo": "la pareja no coincide en es_obligacion"})
            continue
        if ea == "no":
            gold.append({"frag_id": f["frag_id"], "doc_id": f["norma"], "decision": {"es_obligacion": "no", "pares": []}})
            continue
        if pa is None or pb is None or _tipos(pa) != _tipos(pb):
            sin_tipo.append(f["frag_id"])
            gold.append({"frag_id": f["frag_id"], "doc_id": f["norma"], "decision": {"es_obligacion": "si", "pares": [], "sin_tipo": True}})
            continue
        if pa == pb:
            pares = sorted(pa, key=lambda p: (p[0], p[1] or ""))
            gold.append({"frag_id": f["frag_id"], "doc_id": f["norma"], "decision": {"es_obligacion": "si", "pares": [{"tipo": t, "destinatario": d} for t, d in pares]}})
            continue
        sin_dest.append(f["frag_id"])
        tipos = sorted(_tipos(pa))
        gold.append({"frag_id": f["frag_id"], "doc_id": f["norma"], "decision": {"es_obligacion": "si", "pares": [{"tipo": t, "destinatario": None} for t in tipos], "sin_destinatario": True}})
    diag = {}                                                  # diagnóstico estructural por anotador (solo conteos): cuántos de sus fragmentos tienen registro y qué reglas traen
    for c in sorted({x for f in filas for x in f["pareja"].split("-")}):
        suyos = [f["frag_id"] for f in filas if c in f["pareja"].split("-")]
        regs = [registros.get(c, {}).get(i) for i in suyos]
        diag[c] = {"fragmentos_asignados": len(suyos), "con_registro": sum(r is not None for r in regs), "sin_registro": sum(r is None for r in regs),
                   "sin_es_obligacion_valido": sum(1 for r in regs if r is not None and r["es"] is None), "reglas": dict(sorted(Counter(x for r in regs if r is not None for x in r["reglas"]).items()))}
    informe = {"origen": ORIGEN, "diagnostico_por_anotador": diag, "fragmentos_del_lote": len(filas), "fragmentos_en_el_gold": len(gold), "excluidos_de_es_obligacion": {"n": len(excl_es), "detalle": excl_es},
               "sin_tipo": {"n": len(sin_tipo), "frag_ids": sin_tipo, "tratamiento": "cuentan en extracción; se excluyen del eje tipo y del de destinatario"},
               "sin_destinatario": {"n": len(sin_dest), "frag_ids": sin_dest, "tratamiento": "cuentan en extracción y tipo; se excluyen solo del eje destinatario"},
               "por_norma": dict(sorted(Counter(g["doc_id"] for g in gold).items())), "descriptivo": True, "piloto": "no se construye gold del piloto"}
    return gold, informe


def escribir(salida: Path, gold: list[dict], informe: dict) -> Path:
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    ruta = salida / "gold_post_corte.json"
    ruta.write_text(json.dumps(gold, ensure_ascii=False, indent=1), encoding="utf-8")
    informe = {**informe, "gold_post_corte_sha256": hashlib.sha256(ruta.read_bytes()).hexdigest()}
    (salida / "informe_gold_post_corte.json").write_text(json.dumps(informe, ensure_ascii=False, indent=1), encoding="utf-8")
    (salida / "HUELLA_gold_post_corte.txt").write_text(f"{informe['gold_post_corte_sha256']}  gold_post_corte.json\n", encoding="utf-8")
    return ruta


def _inner_postcorte(nombres: list[str], usuario: str) -> str | None:
    """Nombre (ruta dentro del contenedor) del ZIP del export de un CONTENEDOR de SeaDrive del post-corte, o None si no es un contenedor. Un export de INCEpTION (trae `exportedproject.json`) nunca lo es.
    Dos formas reales: `entrega-postcorte-<usuario>.zip` en la raíz, o UN solo `project-postcorte_*.zip` dentro de UNA sola carpeta. Debe haber exactamente un candidato; si hay dos, se rechaza."""
    if "exportedproject.json" in nombres:
        return None
    raiz = [n for n in nombres if "/" not in n and n == f"entrega-postcorte-{usuario}.zip"]
    carpeta = [n for n in nombres if n.count("/") == 1 and n.split("/")[0] and n.endswith(".zip") and n.split("/")[1].startswith("project-postcorte_")]
    candidatos = raiz + carpeta
    if len(candidatos) > 1:
        raise ContenedorInvalido("el contenedor trae más de un ZIP de export posible: no se elige ninguno (revisar a mano)")
    return candidatos[0] if candidatos else None


def zip_del_export(ruta: Path, usuario: str, derivados: Path | None, codigo: str) -> tuple[Path, bool]:
    """(ruta del ZIP del export, venía_en_contenedor). Si `ruta` es un export de INCEpTION, se devuelve tal cual. Si es un contenedor (un ZIP con el ZIP del export adentro, más tiempos y dudas), el ZIP interno se extrae
    BYTE A BYTE a `derivados/<código>_extraido/<nombre>` (el contenedor original no se modifica; solo ese miembro, con tope de tamaño, sin sobrescribir un archivo que ya exista con otro contenido; si existe idéntico se reutiliza)."""
    ruta = Path(ruta)
    with zipfile.ZipFile(ruta) as z:
        interno = _inner_postcorte(z.namelist(), usuario)
        if interno is None:
            if "exportedproject.json" not in z.namelist():
                raise ContenedorInvalido("el archivo no es un export de INCEpTION ni un contenedor reconocible del post-corte")
            return ruta, False
        if derivados is None:
            raise ContenedorInvalido("el export viene en un contenedor y no se dio una carpeta de derivados donde extraer su ZIP interno")
        datos = _leer_acotado(z, interno, TOPE_ZIP_INTERNO)
    nombre = interno.rsplit("/", 1)[-1]
    destino = Path(derivados) / f"{codigo}_extraido"
    destino.mkdir(parents=True, exist_ok=True)
    salida = destino / nombre
    if salida.exists():
        if salida.read_bytes() != datos:
            raise ContenedorInvalido(f"{destino.name}/{nombre} ya existe con otro contenido: no se sobrescribe (revisar a mano)")
    else:
        salida.write_bytes(datos)
    try:
        with zipfile.ZipFile(salida) as zi:
            if "exportedproject.json" not in zi.namelist():
                raise ContenedorInvalido("el ZIP interno del contenedor no es un export de INCEpTION (no trae exportedproject.json)")
    except zipfile.BadZipFile as e:
        raise ContenedorInvalido("el ZIP interno del contenedor está dañado") from e
    return salida, True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--usuarios", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--paquetes", type=Path, required=True)
    ap.add_argument("--export", action="append", default=[], metavar="CODIGO=RUTA", help="export de proyecto de cada anotador del lote (repetible)")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--derivados", type=Path, default=None, help="carpeta (fuera del repositorio) donde se extrae el ZIP interno de un contenedor de SeaDrive; por defecto SALIDA/derivados")
    ap.add_argument("--registro-accesos", type=Path)
    a = ap.parse_args(argv)
    if a.registro_accesos:
        guard.RUTA_LOG = a.registro_accesos
    usuarios = json.loads(a.usuarios.read_text(encoding="utf-8"))
    if sorted(usuarios) != sorted(CODIGOS):
        ap.error("el mapa debe tener los cuatro códigos")
    exports = {}
    for x in a.export:
        c, _, r = x.partition("=")
        if c not in CODIGOS or not r:
            ap.error(f"--export debe ser CODIGO=RUTA con un código A1 a A4: {x}")
        exports[c] = Path(r)
    filas = list(csv.DictReader(open(a.manifest, encoding="utf-8-sig", newline="")))
    faltan = sorted({c for f in filas for c in f["pareja"].split("-")} - set(exports))
    if faltan:
        print(f"GOLD POST-CORTE NO CONSTRUIDO: faltan los exports de {faltan}", file=sys.stderr)
        return 2
    guard.autorizar_test("gold del subconjunto posterior al corte: coincidencia de la pareja por eje (conteos por pantalla; sin etiquetas ni texto en pantalla)", PROPOSITO)
    n2f = {f["nombre_opaco"]: f["frag_id"] for f in filas}
    registros = {}
    desde_contenedor = {}
    derivados = a.derivados or (a.salida / "derivados")
    for c in list(exports):
        exports[c], desde_contenedor[c] = zip_del_export(exports[c], usuarios[c], derivados, c)         # los originales no se tocan
    for c, ruta in exports.items():
        docs = a.paquetes / f"paquete_postcorte_{usuarios[c]}" / "documentos"
        registros[c] = leer_export(ruta, usuarios[c], n2f, lambda n, d=docs: (d / n).read_text(encoding="utf-8"))
    gold, informe = construir(registros, filas)
    informe["exports_desde_contenedor_de_seadrive"] = desde_contenedor
    informe["diagnostico_de_los_exports"] = {c: diagnosticar_export(ruta, n2f) for c, ruta in exports.items()}                # solo conteos estructurales
    ruta = escribir(a.salida, gold, informe)
    print(json.dumps({k: (v["n"] if isinstance(v, dict) and "n" in v else v) for k, v in informe.items() if k in ("fragmentos_del_lote", "fragmentos_en_el_gold", "excluidos_de_es_obligacion", "sin_tipo", "sin_destinatario")},
                     ensure_ascii=False, indent=1))
    print("archivo:", ruta.name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
