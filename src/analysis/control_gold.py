"""Control temprano del gold sobre exports PARCIALES (paso 1 + consistencia). No calcula acuerdo, no imprime etiquetas ni texto y no corrige nada.

Para cada código A1–A4 (mapa privado `{"A1": "<usuario>", ...}` leído en memoria), sobre el ZIP que haya enviado:
  1. identifica su ZIP en `--entrada` (solo los archivos de esa carpeta): `entrega-gold-<usuario>.zip` o, si el nombre es otro (el de la exportación de INCEpTION), el ZIP cuyos autores
     de `annotation/<documento>/<autor>.*` incluyen al usuario. Nunca renombra ni toca el original;
  2. integridad y formato (`recepcion_piloto.examinar_entrega`, sin leer textos): ZIP íntegro, «Export backup archive», solo la anotación del usuario (la de `admin` se excluye y se avisa), `source/`
     con exactamente los documentos de SU paquete y con la huella de `manifest_gold.csv`; capas y tagsets del esquema aprobado (`recepcion_paso1.verificar_esquema`); y que el export traiga
     `annotation/` con XMI (no solo `annotation_ser/`). Un export PARCIAL es válido: los documentos sin anotar o sin terminar solo se cuentan;
  3. consistencia (`consistencia_piloto.violaciones_entrega`) de los documentos terminados: lista las violaciones por regla; las de clase (a) se corrigen solas, las de clase (b) piden corrección.
Salida (FUERA del repositorio): `control_gold.json` (solo códigos y conteos), `violaciones_gold.csv` (código, frag_id interno, regla, clase) y `mensajes_anotadores/mensaje_<código>.txt`:
mensajes NEUTROS (documentos por nombre `frag_…`; la regla en forma neutra; sin etiquetas propias ni ajenas, sin mencionar a otros anotadores). Por pantalla, solo códigos y conteos.
Acceso registrado por `src.guard` con el propósito `gold_control_formato` (lee las anotaciones de los fragmentos del gold; requiere aprobación previa de la investigadora para cada corrida).

Contenedores de SeaDrive: si en `--entrada` hay un ZIP que NO es un export sino un contenedor (trae dentro `entrega-gold-<usuario>.zip`, el CSV de tiempos y `dudas.md`), el control extrae SOLO esos tres miembros (lista cerrada de nombres, con tope de tamaño), byte a byte, a
`derivados/<código>_extraido/` (por defecto junto a `--entrada`, o `--derivados`) y revisa el ZIP interno; el contenedor original no se modifica y si un archivo derivado ya existe con otro contenido no se sobrescribe (error).

Uso:  python -m src.analysis.control_gold --usuarios usuarios_A1_A4.json --entrada exports_parciales --gold-privado gold/privado --paquetes gold/paquetes --salida control_gold_15nov
          --plazo "el lunes 16 de noviembre a las 12:00" [--registro-accesos reports/test_access.log]
Salida: 0 si no hay nada que corregir; 1 si algún anotador tiene algo que corregir o falta su export; 2 error de uso.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

from .. import guard
from .consistencia_piloto import ACLARACION, REGLAS, violaciones_entrega
from .recepcion_paso1 import autores_de, nombres_del_zip, verificar_esquema
from .recepcion_piloto import CODIGOS, examinar_entrega, leer_proyecto

PROPOSITO = "gold_control_formato"


def _manifest(gold_privado: Path) -> list[dict]:
    with open(Path(gold_privado) / "manifest_gold.csv", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class ContenedorInvalido(RuntimeError):
    """El contenedor de SeaDrive no se puede abrir sin tocar lo que ya hay en `derivados/`."""


def _inner_de_contenedor(nombres: list[str], usuario: str) -> str | None:
    """Nombre del `entrega-gold-<usuario>.zip` de un CONTENEDOR de SeaDrive (un ZIP que trae dentro el ZIP de la entrega, el CSV de tiempos y `dudas.md`), o None si no lo es.
    Un export de INCEpTION (trae `exportedproject.json`) nunca es un contenedor; el ZIP interno debe ser UNO solo, estar en la raíz del contenedor y ser el del usuario."""
    if "exportedproject.json" in nombres:
        return None
    internos = [n for n in nombres if "/" not in n and n.startswith("entrega-gold-") and n.endswith(".zip")]
    return internos[0] if len(internos) == 1 and internos[0] == f"entrega-gold-{usuario}.zip" else None


TOPE_ZIP_INTERNO = 200 * 1024 * 1024        # bytes: un export de 70 documentos pesa unos pocos MB
TOPE_OTROS = 5 * 1024 * 1024                # tiempos y dudas.md


def _leer_acotado(z: zipfile.ZipFile, nombre: str, tope: int) -> bytes:
    """Lee un miembro sin pasar del tope (no se confía en el tamaño declarado en la cabecera): si lo supera, ContenedorInvalido."""
    with z.open(nombre) as f:
        datos = f.read(tope + 1)
    if len(datos) > tope:
        raise ContenedorInvalido(f"el miembro «{nombre}» del contenedor supera el tope de {tope // (1024 * 1024)} MiB: no se extrae")
    return datos


def _extraer_contenedor(contenedor: Path, interno: str, usuario: str, destino: Path) -> Path:
    """Extrae a `destino` (`derivados/<código>_extraido/`), byte a byte, SOLO tres miembros esperados de la raíz del contenedor: el ZIP interno, `tiempos-gold-<usuario>.csv` y `dudas.md`
    (lista cerrada de nombres: cualquier otro miembro, con directorios, `..`, `:` o barras, se ignora) y con tope de tamaño. El contenedor original NO se modifica.
    Si un archivo ya existe con otro contenido, no se sobrescribe: se lanza ContenedorInvalido. Si existe idéntico, se reutiliza (la corrida es repetible)."""
    permitidos = {interno: TOPE_ZIP_INTERNO, f"tiempos-gold-{usuario}.csv": TOPE_OTROS, "dudas.md": TOPE_OTROS}
    if any(Path(n).name != n or n in ("", ".", "..") for n in permitidos):
        raise ContenedorInvalido("nombre de miembro no válido (el usuario no puede traer separadores de ruta)")
    destino.mkdir(parents=True, exist_ok=True)
    base = destino.resolve()
    with zipfile.ZipFile(contenedor) as z:
        presentes = set(z.namelist())
        for n, tope in permitidos.items():
            if n not in presentes:
                continue
            ruta = (destino / n).resolve()
            if not ruta.is_relative_to(base) or ruta.parent != base:
                raise ContenedorInvalido(f"«{n}» saldría de la carpeta de derivados: no se extrae")
            datos = _leer_acotado(z, n, tope)
            if ruta.exists():
                if ruta.read_bytes() != datos:
                    raise ContenedorInvalido(f"{destino.name}/{n} ya existe con otro contenido: no se sobrescribe (revisar a mano)")
                continue
            ruta.write_bytes(datos)
    return destino / interno


def _zip_de(entrada: Path, usuario: str, codigo: str | None = None, derivados: Path | None = None) -> tuple[Path | None, bool]:
    """(ruta del ZIP del export, desde_contenedor). Si en `entrada` solo hay un CONTENEDOR de SeaDrive, extrae el ZIP interno a `derivados/<código>_extraido/` sin tocar el original."""
    zips = sorted(p for p in Path(entrada).iterdir() if p.is_file() and p.suffix == ".zip")
    exacto = [p for p in zips if p.name == f"entrega-gold-{usuario}.zip"]
    if exacto:
        return exacto[0], False
    por_autor = [p for p in zips if usuario in autores_de(nombres_del_zip(p) or [])]
    if por_autor:
        return por_autor[0], False
    if codigo and derivados is not None:
        for p in zips:
            interno = _inner_de_contenedor(nombres_del_zip(p) or [], usuario)
            if interno:
                return _extraer_contenedor(p, interno, usuario, Path(derivados) / f"{codigo}_extraido"), True
    return None, False


def _neutral(problema: str) -> str:
    """Los motivos técnicos de `examinar_entrega` pueden traer nombres de usuario: al mensaje y al informe solo pasa una frase neutra, sin ningún nombre."""
    if "otros usuarios" in problema:
        return "el export contiene anotaciones o estados de un usuario distinto del tuyo: exporta solo desde el proyecto en el que anotaste con tu usuario"
    return problema


def controlar(codigo: str, usuario: str, zip_ruta: Path | None, filas: list[dict], paquetes: Path, manifest_csv: Path, desde_contenedor: bool = False) -> tuple[dict, list[dict]]:
    """({resultado por código}, [violaciones {frag_id, regla}]) de un anotador. Solo conteos y motivos técnicos."""
    mios = [f for f in filas if codigo in f["pareja"].split("-")]
    res: dict = {"recibido": zip_ruta is not None, "documentos_del_anotador": len(mios)}
    if desde_contenedor:
        res["desde_contenedor_de_seadrive"] = True
    if zip_ruta is None:
        return res, []
    ex = examinar_entrega(zip_ruta, usuario, {f["nombre_opaco"]: f["sha256"] for f in mios})
    problemas = [_neutral(p) for p in ex["bloqueantes"]]
    with zipfile.ZipFile(zip_ruta) as z:
        nombres = z.namelist()
        if "exportedproject.json" in nombres:
            problemas += verificar_esquema(leer_proyecto(z.read("exportedproject.json"))[0])
        if not any(n.startswith("annotation/") and n.endswith(".zip") and n.split("/")[-1] != "INITIAL_CAS.zip" for n in nombres):
            problemas.append("el export no trae la carpeta annotation/ con las anotaciones XMI (¿se exportó con otro formato?)")
    res.update({"formato_ok": not problemas, "problemas_de_formato": problemas, "terminados": len(ex["terminados"]), "sin_terminar": len(ex["sin_terminar"]),
                "sin_anotar": len(ex["sin_anotar"]), "avisos_admin": ex.get("excluidos", {})})
    if problemas:
        return res, []
    docs = Path(paquetes) / f"paquete_gold_{usuario}" / "documentos"
    vs, revisados = violaciones_entrega(zip_ruta, usuario, manifest_csv, docs)
    res["documentos_revisados"] = revisados
    res["violaciones_por_regla"] = dict(sorted(Counter(v["regla"] for v in vs).items()))
    res["casos_b"] = sum(1 for v in vs if REGLAS[v["regla"]]["clase"] == "b")
    return res, vs


def mensaje(codigo: str, res: dict, vs: list[dict], nombres: dict[str, str], plazo: str) -> str | None:
    """Mensaje neutro para el anotador, o None si no hay nada que corregir. Sin etiquetas ni otros anotadores; documentos por nombre `frag_…`."""
    if not res["recibido"]:
        return ("Hola. Todavía no recibimos tu export parcial del gold. Por favor expórtalo con «Export backup archive» y formato «UIMA CAS XMI (XML 1.0)» y envíalo tal cual, "
                f"sin abrirlo ni renombrar su contenido. Plazo: {plazo}. Si algo de la interfaz no funciona, escríbeme y no improvises.\n")
    lineas: list[str] = []
    if not res.get("formato_ok", True):
        lineas.append("Revisión técnica del export (sin ver tus etiquetas):\n" + "\n".join(f"- {p}" for p in res["problemas_de_formato"]) +
                      "\nPor favor corrige esto y vuelve a exportar con «Export backup archive» y «UIMA CAS XMI (XML 1.0)».")
    mias = [v for v in vs if REGLAS[v["regla"]]["clase"] == "b"]
    if mias:
        por_doc: dict[str, list[str]] = {}
        for v in mias:
            por_doc.setdefault(nombres[v["frag_id"]], []).append(v["regla"])
        detalle = "\n".join(f"- {d}: {' '.join(dict.fromkeys(REGLAS[r]['mensaje'] for r in sorted(set(rs))))}" for d, rs in sorted(por_doc.items()))
        lineas.append(f"Encontramos {len(por_doc)} documento(s) cuyas anotaciones no cumplen una regla de consistencia del esquema.\n\n" + ACLARACION +
                      "\n\nCorrige SOLO estos documentos en INCEpTION, según la regla indicada (la decisión sobre qué etiqueta corresponde es tuya; no te decimos cuál elegir), "
                      "y márcalos de nuevo como terminados:\n" + detalle)
    if not lineas:
        return None
    return (f"Hola. Gracias por tu export parcial del gold ({codigo}). Al revisarlo:\n\n" + "\n\n".join(lineas) +
            f"\n\nPlazo para reenviar lo corregido: {plazo}. La entrega final sigue siendo el martes 17 de noviembre a las 20:00. No comentes casos con nadie.\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--usuarios", type=Path, required=True)
    ap.add_argument("--entrada", type=Path, required=True)
    ap.add_argument("--gold-privado", type=Path, required=True, help="gold/privado (manifest_gold.csv)")
    ap.add_argument("--paquetes", type=Path, required=True, help="gold/paquetes (documentos de cada paquete, para la comparación de texto)")
    ap.add_argument("--salida", type=Path, required=True, help="carpeta FUERA del repositorio")
    ap.add_argument("--derivados", type=Path, help="carpeta de derivados (por defecto, `derivados` junto a --entrada): aquí se extrae el ZIP interno de un contenedor de SeaDrive a <código>_extraido/")
    ap.add_argument("--plazo", required=True, help="plazo de reenvío para los mensajes, p. ej. «el lunes 16 de noviembre a las 12:00»")
    ap.add_argument("--registro-accesos", type=Path)
    a = ap.parse_args(argv)
    if a.registro_accesos:
        guard.RUTA_LOG = a.registro_accesos
    usuarios = json.loads(a.usuarios.read_text(encoding="utf-8"))
    if sorted(usuarios) != sorted(CODIGOS):
        ap.error("el mapa debe tener los cuatro códigos")
    guard.autorizar_test("gold: control temprano de formato y consistencia sobre exports parciales (por código; sin etiquetas ni texto en pantalla)", PROPOSITO)
    filas = _manifest(a.gold_privado)
    nombres = {f["frag_id"]: f["nombre_opaco"] for f in filas}
    manifest_csv = a.gold_privado / "manifest_gold.csv"
    a.salida.mkdir(parents=True, exist_ok=True)
    (a.salida / "mensajes_anotadores").mkdir(exist_ok=True)
    informe: dict = {}
    todas: list[dict] = []
    pendiente = False
    for cod in CODIGOS:
        try:
            ruta, contenedor = _zip_de(a.entrada, usuarios[cod], cod, a.derivados or (a.entrada.parent / "derivados"))
        except ContenedorInvalido as e:
            print(f"CONTENEDOR NO PROCESADO ({cod}): {e}", file=sys.stderr)
            return 2
        res, vs = controlar(cod, usuarios[cod], ruta, filas, a.paquetes, manifest_csv, contenedor)
        informe[cod] = res
        todas += [{"codigo": cod, **v} for v in vs]
        msg = mensaje(cod, res, vs, nombres, a.plazo)
        if msg:
            pendiente = True
            (a.salida / "mensajes_anotadores" / f"mensaje_{cod}.txt").write_text(msg, encoding="utf-8")
    (a.salida / "control_gold.json").write_text(json.dumps(informe, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(a.salida / "violaciones_gold.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["codigo", "frag_id", "regla_id", "regla_violada", "clase"])
        for r in sorted(todas, key=lambda r: (r["codigo"], r["frag_id"], r["regla"])):
            w.writerow([r["codigo"], r["frag_id"], r["regla"], REGLAS[r["regla"]]["regla"], REGLAS[r["regla"]]["clase"]])
    print(json.dumps({c: {k: v for k, v in r.items() if k != "problemas_de_formato"} | ({"problemas_de_formato": len(r["problemas_de_formato"])} if "problemas_de_formato" in r else {})
                      for c, r in informe.items()}, ensure_ascii=False, indent=1))
    return 1 if pendiente else 0


if __name__ == "__main__":
    sys.exit(main())
