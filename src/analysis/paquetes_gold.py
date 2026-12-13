"""Paquetes del gold por anotador (diseño de la investigadora, 2026-11-13, registrado en `docs/decisiones/plan_analisis_estadistico.md` §10 ANTES de armar nada).

Diseño: gold = los fragmentos de la muestra de test v4 que NO están en el piloto (134 de 196). Seis lotes (≈22 fragmentos), cada documento entero en un solo lote (semilla 42; reparto voraz por tamaño con
desempate barajado). Un lote por pareja de anotadores (A1–A2, A1–A3, A1–A4, A2–A3, A2–A4, A3–A4); la correspondencia lote→pareja equilibra la carga de anotación por anotador. Adjudica un anotador que no esté
en la pareja, de modo que cada uno adjudique uno o dos lotes y quede equilibrada la carga total (anotados + adjudicados). Todo determinista.

Este módulo LEE texto del test (la muestra v4) solo para copiar bytes a archivos de `documentos/` con nombre opaco: NO decodifica para mostrar ni imprime texto; por pantalla salen conteos, nombres y huellas.
El acceso queda registrado por `src.guard` con el propósito `gold_paquetes` (aprobado por la investigadora el 2026-11-13).

Uso:  python -m src.analysis.paquetes_gold armar --muestra <muestra.parquet> --manifest-piloto <manifest_opaco.csv> --salida <gold/> --usuarios <usuarios_A1_A4.json> --guia <guia.md> --hoja <hoja.md> --instructivo <instructivo.md> --version-guia v2.1 --plantilla-proyecto <piloto_limpio.zip> [--registro-accesos reports/test_access.log]
      python -m src.analysis.paquetes_gold actualizar-guia --salida <gold/> --usuarios ... --guia <v2.2> --hoja ... --instructivo ... --version-guia v2.2   (regenera guía, hoja, instructivo, LEEME y huellas; no vuelve a leer el test)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import random
import shutil
import sys
import zipfile
from pathlib import Path

from .. import guard

CODIGOS = ("A1", "A2", "A3", "A4")
PAREJAS = (("A1", "A2"), ("A1", "A3"), ("A1", "A4"), ("A2", "A3"), ("A2", "A4"), ("A3", "A4"))
SEMILLA = 42
N_LOTES = 6
PROPOSITO = "gold_paquetes"
FECHA_FIJA = (1980, 1, 1, 0, 0, 0)


class PaquetesInvalidos(ValueError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def lotes_por_documento(conteos: dict[str, int], n_lotes: int = N_LOTES, semilla: int = SEMILLA) -> list[list[str]]:
    """Reparte documentos ENTEROS en `n_lotes` lotes: orden barajado con la semilla, luego por tamaño descendente (estable) y cada documento al lote con menos fragmentos (empate: el de menor índice)."""
    if len(conteos) < n_lotes:
        raise PaquetesInvalidos(f"hay {len(conteos)} documentos y se piden {n_lotes} lotes")
    docs = sorted(conteos)
    random.Random(semilla).shuffle(docs)
    docs.sort(key=lambda d: -conteos[d])
    lotes: list[list[str]] = [[] for _ in range(n_lotes)]
    tam = [0] * n_lotes
    for d in docs:
        i = min(range(n_lotes), key=lambda k: (tam[k], k))
        lotes[i].append(d)
        tam[i] += conteos[d]
    return [sorted(l) for l in lotes]


def _cargas_anotacion(tamanos: list[int], perm: tuple[int, ...]) -> dict[str, int]:
    carga = {c: 0 for c in CODIGOS}
    for lote, p in enumerate(perm):
        for c in PAREJAS[p]:
            carga[c] += tamanos[lote]
    return carga


def asignar_lotes_a_parejas(tamanos: list[int]) -> tuple[int, ...]:
    """`perm[i]` = índice de PAREJAS que anota el lote i. Elige la permutación que minimiza (máx − mín) de la carga de anotación por anotador; empate: la primera en orden lexicográfico."""
    mejor = None
    for perm in itertools.permutations(range(len(PAREJAS))):
        c = _cargas_anotacion(tamanos, perm)
        clave = (max(c.values()) - min(c.values()), perm)
        if mejor is None or clave < mejor:
            mejor = clave
    return mejor[1]


def asignar_adjudicadores(tam_por_pareja: list[int]) -> tuple[str, ...]:
    """`res[p]` = anotador que adjudica el lote de la pareja p (fuera de la pareja). Cada anotador adjudica 1 o 2 lotes; se minimiza (máx − mín) de la carga total (anotados + adjudicados); empate: lexicográfico."""
    base = {c: sum(tam_por_pareja[p] for p, par in enumerate(PAREJAS) if c in par) for c in CODIGOS}
    candidatos = [[c for c in CODIGOS if c not in par] for par in PAREJAS]
    mejor = None
    for eleccion in itertools.product(*candidatos):
        n = {c: eleccion.count(c) for c in CODIGOS}
        if any(not (1 <= v <= 2) for v in n.values()):
            continue
        carga = dict(base)
        for p, a in enumerate(eleccion):
            carga[a] += tam_por_pareja[p]
        clave = (max(carga.values()) - min(carga.values()), eleccion)
        if mejor is None or clave < mejor:
            mejor = clave
    if mejor is None:
        raise PaquetesInvalidos("no hay asignación de adjudicadores posible")
    return mejor[1]


def nombres_opacos(frag_ids: list[str], semilla: int = SEMILLA, excluir: set[str] = frozenset()) -> dict[str, str]:
    """Un nombre `frag_<10 hex>.txt` por fragmento (el mismo para los dos anotadores de la pareja), distinto de los del piloto; reproducible con la semilla."""
    rng = random.Random(semilla)
    nombres: set[str] = set()
    while len(nombres) < len(frag_ids):
        n = f"frag_{rng.getrandbits(40):010x}.txt"
        if n not in excluir:
            nombres.add(n)
    lista = sorted(nombres)
    rng.shuffle(lista)
    return dict(zip(sorted(frag_ids), lista))


def disenar(gold: list[tuple[str, str]], semilla: int = SEMILLA) -> dict:
    """`gold`: [(frag_id, doc_id)]. Devuelve el diseño completo (lotes, parejas, adjudicadores, cargas) sin tocar ningún texto."""
    por_doc: dict[str, list[str]] = {}
    for f, d in gold:
        por_doc.setdefault(d, []).append(f)
    lotes_docs = lotes_por_documento({d: len(v) for d, v in por_doc.items()}, N_LOTES, semilla)
    tamanos = [sum(len(por_doc[d]) for d in docs) for docs in lotes_docs]
    perm = asignar_lotes_a_parejas(tamanos)
    # orden de salida: por pareja (A1–A2 … A3–A4)
    por_pareja = [None] * len(PAREJAS)
    for lote, p in enumerate(perm):
        por_pareja[p] = lote
    tam_pareja = [tamanos[por_pareja[p]] for p in range(len(PAREJAS))]
    adj = asignar_adjudicadores(tam_pareja)
    lotes = []
    for p, par in enumerate(PAREJAS):
        l = por_pareja[p]
        lotes.append({"lote": f"L{p + 1}", "pareja": list(par), "adjudica": adj[p], "documentos": lotes_docs[l], "fragmentos": sorted(f for d in lotes_docs[l] for f in por_doc[d])})
    anot = {c: sum(len(l["fragmentos"]) for l in lotes if c in l["pareja"]) for c in CODIGOS}
    adjd = {c: sum(len(l["fragmentos"]) for l in lotes if l["adjudica"] == c) for c in CODIGOS}
    return {"semilla": semilla, "fragmentos": len(gold), "documentos": len(por_doc), "lotes": lotes, "tamano_por_lote": {l["lote"]: len(l["fragmentos"]) for l in lotes},
            "fragmentos_anotados_por_anotador": anot, "fragmentos_adjudicados_por_anotador": adjd, "carga_total_por_anotador": {c: anot[c] + adjd[c] for c in CODIGOS},
            "lotes_adjudicados_por_anotador": {c: sum(l["adjudica"] == c for l in lotes) for c in CODIGOS}}


def _leeme(codigo: str, usuario: str, lotes: list[dict], n_docs: int, version_guia: str) -> str:
    return f"""# Paquete del conjunto de referencia (gold) — {usuario}

**Guía en este paquete: {version_guia}.** Si recibes otra versión antes de empezar, usa la más nueva.

## Qué vas a anotar
- **{n_docs} documentos** (un fragmento por documento, nombres `frag_xxxxxxxxxx.txt`) en la carpeta `documentos/`.
- Cada documento lo anota otra persona más; **no comentes tus decisiones con nadie** hasta que la coordinadora lo indique. Tus dudas van en `dudas.md`.

## Plazos
- **Domingo 15 de noviembre, 18:00:** envía un export parcial (lo que lleves, aunque no hayas terminado) para un control temprano de formato.
- **Martes 17 de noviembre, 20:00:** entrega final (antes, si terminas antes).

## Pasos
1. Abre INCEpTION. Crea un proyecto **NUEVO** desde la plantilla: en la página de inicio pulsa **Import project** y elige `proyecto/gold_plantilla.zip` (trae las capas y los tagsets del esquema aprobado, sin documentos). **No uses el proyecto del piloto.**
2. En el proyecto: **Settings → Documents** → importar documentos, formato **Plain text**, y selecciona **todos** los archivos de `documentos/` (Ctrl+A). Comprueba que la lista muestre **{n_docs}** documentos.
3. Entra y anota **siempre con tu propio usuario; nunca anotes como `admin`** (la cuenta `admin` solo administra el proyecto; una anotación o estado de `admin` queda como desviación del protocolo). Sigue la guía; no uses herramientas de IA ni consultes las normas citadas.
   - En cada documento marca primero `es_obligacion` (**sí** o **no**) en el panel de metadatos (`ExtraccionObligacion`).
   - Los pares (tipo, destinatario) **no se crean seleccionando texto**: `ClasificacionObligacion` es una capa de metadatos del documento. En ese mismo panel pulsa el botón **«+»** de `ClasificacionObligacion`: cada pulsación crea **un par**; elige su tipo y su destinatario (o déjalo vacío si el texto no lo dice). Un par por conducta.
   - Un **«sí»** lleva al menos un par con tipo. Un **«no»** no lleva pares; si es definición, ámbito, objeto o competencia enunciada, marca `subtipo_no_obligacion` = `constitutiva`.
4. Termina cada documento con el **candado** (o `Ctrl+End`).
5. Exporta como indica `instructivo/1_instructivo_pares_y_export.md`: **Export backup archive** y, como formato secundario, **UIMA CAS XMI (XML 1.0)**. Antes de enviar, comprueba que el ZIP traiga la carpeta `annotation/`.
6. Envía **sin abrir ni renombrar el contenido** el ZIP como `entrega-gold-{usuario}.zip` y `tiempos.csv` como `tiempos-gold-{usuario}.csv` (una línea por sesión de trabajo), más `dudas.md`, a la carpeta de entrega que te indique la coordinadora.

## Contenido del paquete
`LEEME_gold.md` · `guia/` · `instructivo/` · `documentos/` · `proyecto/gold_plantilla.zip` · `tiempos.csv` · `dudas.md` · `SHA256SUMS.txt`
"""


def _copiar_zip_determinista(origen_dir: Path, destino: Path) -> str:
    destino.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(x for x in origen_dir.rglob("*") if x.is_file()):
            zi = zipfile.ZipInfo(p.relative_to(origen_dir).as_posix(), FECHA_FIJA)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, p.read_bytes())
    return sha256_bytes(destino.read_bytes())


def plantilla_sin_documentos(zip_origen: Path, zip_destino: Path, nombre: str = "gold_telecom_v1") -> dict:
    """Proyecto INCEpTION vacío (capas y tagsets del esquema aprobado) a partir de un export con la misma configuración: se lee SOLO `exportedproject.json` (ningún documento) y se escribe un ZIP con ese archivo sin documentos ni anotaciones."""
    with zipfile.ZipFile(zip_origen) as z:
        proyecto = json.loads(z.read("exportedproject.json").decode("utf-8"))
    # el export de origen no puede traer a ningún anotador: solo la cuenta `admin` (permisos del creador del proyecto); si trae otra cosa, se aborta en vez de arrastrarla a la plantilla
    ajenos = {p.get("user") for p in proyecto.get("project_permissions", [])} - {"admin"}
    if ajenos or proyecto.get("project_users"):
        raise PaquetesInvalidos("el export de origen de la plantilla trae usuarios distintos de admin (permisos o project_users): no se usa")
    proyecto["name"] = nombre
    proyecto["slug"] = nombre
    proyecto["source_documents"] = []
    proyecto["annotation_documents"] = []
    proyecto["description"] = "Conjunto de referencia (gold): capas y tagsets del esquema aprobado, sin documentos"
    zip_destino.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_destino, "w", zipfile.ZIP_DEFLATED) as z:
        zi = zipfile.ZipInfo("exportedproject.json", FECHA_FIJA)
        zi.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(zi, json.dumps(proyecto, ensure_ascii=False))
    return {"capas": len(proyecto.get("layers", [])), "tagsets": len(proyecto.get("tag_sets", []))}


def _escribir_paquete(salida: Path, codigo: str, usuario: str, disenio: dict, nombres: dict[str, str], textos: dict[str, bytes] | None, guia: Path, hoja: Path, instructivo: Path,
                      version_guia: str, plantilla: Path | None, plantilla_info: dict | None = None) -> str:
    raiz = salida / "paquetes" / nombre_paquete(usuario)
    lotes = [l for l in disenio["lotes"] if codigo in l["pareja"]]
    frags = sorted(f for l in lotes for f in l["fragmentos"])
    if raiz.exists():
        for sub in ("guia", "instructivo"):
            shutil.rmtree(raiz / sub, ignore_errors=True)
    (raiz / "guia").mkdir(parents=True, exist_ok=True)
    (raiz / "instructivo").mkdir(parents=True, exist_ok=True)
    shutil.copy2(guia, raiz / "guia" / f"guia_anotacion_{version_guia}.md")
    shutil.copy2(hoja, raiz / "guia" / f"hoja_rapida_{version_guia}.md")
    shutil.copy2(instructivo, raiz / "instructivo" / "1_instructivo_pares_y_export.md")
    (raiz / "LEEME_gold.md").write_text(_leeme(codigo, usuario, lotes, len(frags), version_guia), encoding="utf-8")
    if textos is not None:
        (raiz / "documentos").mkdir(exist_ok=True)
        for f in frags:
            (raiz / "documentos" / nombres[f]).write_bytes(textos[f])
        (raiz / "proyecto").mkdir(exist_ok=True)
        if plantilla is not None:
            shutil.copy2(plantilla, raiz / "proyecto" / "gold_plantilla.zip")
        (raiz / "tiempos.csv").write_text("fecha,hora_inicio,hora_fin,documentos_terminados,observaciones\n", encoding="utf-8")
        (raiz / "dudas.md").write_text("# Lista de dudas\n\nAnota cada duda sin comentarla con nadie. Envía este archivo con tu entrega.\n\n| documento | duda | cómo la resolví con la guía |\n|---|---|---|\n|  |  |  |\n", encoding="utf-8")
    sumas = []
    for p in sorted(x for x in raiz.rglob("*") if x.is_file() and x.name != "SHA256SUMS.txt"):
        sumas.append(f"{sha256_bytes(p.read_bytes())}  {p.relative_to(raiz).as_posix()}")
    (raiz / "SHA256SUMS.txt").write_text("\n".join(sumas) + "\n", encoding="utf-8")
    return _copiar_zip_determinista(raiz, salida / "paquetes" / f"{nombre_paquete(usuario)}.zip")


def armar(muestra, piloto_manifest: Path, salida: Path, usuarios: dict[str, str], guia: Path, hoja: Path, instructivo: Path, version_guia: str, plantilla: Path | None) -> dict:
    """`muestra`: DataFrame con frag_id, doc_id, texto (la muestra v4 de test). No imprime texto; escribe `salida/privado/*` (solo coordinadora) y `salida/paquetes/*`."""
    import pandas as pd
    if sorted(usuarios) != sorted(CODIGOS):
        raise PaquetesInvalidos("se esperan los cuatro códigos")
    pil = {r["frag_id"]: r for r in csv.DictReader(open(piloto_manifest, encoding="utf-8-sig", newline=""))}
    m = pd.DataFrame(muestra)[["frag_id", "doc_id", "texto"]]
    if not m.frag_id.is_unique:
        raise PaquetesInvalidos("frag_id repetidos en la muestra")
    if not set(pil) <= set(m.frag_id):
        raise PaquetesInvalidos("el piloto no está contenido en la muestra")
    for r in m[m.frag_id.isin(set(pil))].itertuples():                    # comprobación de que `texto` es el mismo contenido que se subió en el piloto (por huella, sin mostrarlo)
        if sha256_bytes(r.texto.encode("utf-8")) != pil[r.frag_id]["sha256"]:
            raise PaquetesInvalidos("el texto de un fragmento del piloto no coincide con la huella entregada")
    g = m[~m.frag_id.isin(set(pil))].sort_values("frag_id")
    if (Path(salida) / "privado").exists():
        raise PaquetesInvalidos(f"{salida} ya tiene un diseño: no se sobrescribe (usar actualizar-guia)")
    disenio = disenar(list(zip(g.frag_id, g.doc_id)))
    nombres = nombres_opacos(list(g.frag_id), SEMILLA, {r["nombre_opaco"] for r in pil.values()})
    textos = {r.frag_id: r.texto.encode("utf-8") for r in g.itertuples()}
    doc_de = dict(zip(g.frag_id, g.doc_id))
    priv = Path(salida) / "privado"
    priv.mkdir(parents=True)
    filas = []
    for l in disenio["lotes"]:
        for f in l["fragmentos"]:
            filas.append({"frag_id": f, "nombre_opaco": nombres[f], "sha256": sha256_bytes(textos[f]), "bytes": len(textos[f]), "doc_id": doc_de[f], "lote": l["lote"],
                          "pareja": "-".join(l["pareja"]), "adjudica": l["adjudica"]})
    with open(priv / "manifest_gold.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(sorted(filas, key=lambda r: r["frag_id"]))
    (priv / "asignacion_gold.json").write_text(json.dumps({k: v for k, v in disenio.items() if k != "lotes"} | {"lotes": [{k: v for k, v in l.items() if k != "fragmentos"} | {"n": len(l["fragmentos"])} for l in disenio["lotes"]]}, ensure_ascii=False, indent=1), encoding="utf-8")
    conjunto = sha256_bytes("\n".join(f"{r['nombre_opaco']}\t{r['sha256']}" for r in sorted(filas, key=lambda r: r["nombre_opaco"])).encode("utf-8"))
    (priv / "HUELLAS_gold.json").write_text(json.dumps({"documentos": len(filas), "conjunto_sha256": conjunto, "archivos": {r["nombre_opaco"]: r["sha256"] for r in filas}}, indent=1), encoding="utf-8")
    plantilla_info = None
    if plantilla is not None:
        plantilla_info = plantilla_sin_documentos(plantilla, Path(salida) / "plantilla" / "gold_plantilla.zip")
    huellas = {}
    for c in CODIGOS:
        huellas[c] = _escribir_paquete(Path(salida), c, usuarios[c], disenio, nombres, textos, guia, hoja, instructivo, version_guia,
                                       (Path(salida) / "plantilla" / "gold_plantilla.zip") if plantilla is not None else None, plantilla_info)
    _huellas_paquetes(Path(salida), huellas, version_guia, usuarios)
    return {"diseno": {k: v for k, v in disenio.items() if k != "lotes"}, "huellas_paquetes": huellas, "conjunto_sha256": conjunto, "plantilla": plantilla_info}


def nombre_paquete(usuario: str) -> str:
    """El paquete (carpeta y ZIP) se nombra con el usuario del anotador, nunca con su código A1–A4: la correspondencia código–usuario queda solo en `privado/`."""
    return f"paquete_gold_{usuario}"


def _huellas_paquetes(salida: Path, huellas: dict[str, str], version_guia: str, usuarios: dict[str, str]) -> None:
    """Huella de cada ZIP: un `.sha256` por anotador junto a su ZIP (solo su archivo) y el resumen con códigos en `privado/` (solo coordinadora)."""
    for c, h in huellas.items():
        (salida / "paquetes" / f"{nombre_paquete(usuarios[c])}.zip.sha256").write_text(f"{h}  {nombre_paquete(usuarios[c])}.zip\n", encoding="utf-8")
    (salida / "privado" / "HUELLAS_paquetes.txt").write_text(f"# guía {version_guia}\n" + "\n".join(f"{c}  {h}  {nombre_paquete(usuarios[c])}.zip" for c, h in sorted(huellas.items())) + "\n", encoding="utf-8")


def actualizar_guia(salida: Path, usuarios: dict[str, str], guia: Path, hoja: Path, instructivo: Path, version_guia: str) -> dict:
    """Cambia guía, hoja rápida, instructivo y LEEME de los cuatro paquetes y regenera las huellas, SIN volver a leer el test (usa el diseño ya guardado)."""
    asig = json.loads((Path(salida) / "privado" / "asignacion_gold.json").read_text(encoding="utf-8"))
    filas = list(csv.DictReader(open(Path(salida) / "privado" / "manifest_gold.csv", encoding="utf-8-sig", newline="")))
    lotes = []
    for l in asig["lotes"]:
        lotes.append({**l, "fragmentos": sorted(r["frag_id"] for r in filas if r["lote"] == l["lote"])})
    disenio = {**asig, "lotes": lotes}
    nombres = {r["frag_id"]: r["nombre_opaco"] for r in filas}
    huellas = {}
    for c in CODIGOS:
        huellas[c] = _escribir_paquete(Path(salida), c, usuarios[c], disenio, nombres, None, guia, hoja, instructivo, version_guia, None)
    for c in CODIGOS:                                                         # las huellas de contenido (documentos, plantilla) no cambian; se recalculan con la nueva guía
        raiz = Path(salida) / "paquetes" / nombre_paquete(usuarios[c])
        sumas = [f"{sha256_bytes(p.read_bytes())}  {p.relative_to(raiz).as_posix()}" for p in sorted(x for x in raiz.rglob("*") if x.is_file() and x.name != "SHA256SUMS.txt")]
        (raiz / "SHA256SUMS.txt").write_text("\n".join(sumas) + "\n", encoding="utf-8")
        huellas[c] = _copiar_zip_determinista(raiz, Path(salida) / "paquetes" / f"{nombre_paquete(usuarios[c])}.zip")
    _huellas_paquetes(Path(salida), huellas, version_guia, usuarios)
    return {"huellas_paquetes": huellas, "version_guia": version_guia}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nombre in ("armar", "actualizar-guia"):
        p = sub.add_parser(nombre)
        p.add_argument("--salida", type=Path, required=True)
        p.add_argument("--usuarios", type=Path, required=True)
        p.add_argument("--guia", type=Path, required=True)
        p.add_argument("--hoja", type=Path, required=True)
        p.add_argument("--instructivo", type=Path, required=True)
        p.add_argument("--version-guia", required=True)
        p.add_argument("--registro-accesos", type=Path)
        if nombre == "armar":
            p.add_argument("--muestra", type=Path, required=True)
            p.add_argument("--manifest-piloto", type=Path, required=True)
            p.add_argument("--plantilla-proyecto", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.registro_accesos:
        guard.RUTA_LOG = a.registro_accesos
    usuarios = json.loads(a.usuarios.read_text(encoding="utf-8"))
    try:
        if a.cmd == "armar":
            import pandas as pd
            guard.autorizar_test("gold: armado de los paquetes por anotador (134 fragmentos de la muestra v4 fuera del piloto); se copian bytes a documentos con nombre opaco, sin leer ni imprimir texto", PROPOSITO)
            muestra = pd.read_parquet(a.muestra, columns=["frag_id", "doc_id", "texto"])
            r = armar(muestra, a.manifest_piloto, a.salida, usuarios, a.guia, a.hoja, a.instructivo, a.version_guia, a.plantilla_proyecto)
        else:
            r = actualizar_guia(a.salida, usuarios, a.guia, a.hoja, a.instructivo, a.version_guia)
    except PaquetesInvalidos as e:
        print("PAQUETES NO ARMADOS:", e, file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
