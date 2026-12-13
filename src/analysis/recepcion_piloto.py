"""Recepción del piloto con cuatro anotadores externos (A1–A4): verificación de cada export, importación y acuerdo.

Entrada: cuatro «Export backup archive» de INCEpTION 36.5 (UIMA XMI CAS 1.0), uno por anotador (`entrega-<usuario>.zip`).
Los nombres de usuario de INCEpTION y su correspondencia con los códigos A1–A4 NO están en el repositorio: se pasan en un JSON
privado, `{"A1": "usuario1", ...}`.

Pasos (ver `docs/decisiones/procedimiento_recepcion_piloto.md`):
  1. `verificar_entrega`: el ZIP es íntegro; trae SOLO la anotación del usuario esperado (la de `admin` se EXCLUYE y no hace fallar la entrega: ver `USUARIOS_EXCLUIDOS`; la de cualquier otro usuario sí); los documentos de
     `source/` son exactamente los del piloto v3 (nombres y SHA-256 contra `HUELLAS.json`); el usuario anotó los 62 y todos están
     FINISHED en `exportedproject.json`. Sin leer ningún texto de los documentos (solo se resumen bytes).
  2. `importar_entrega`: importa con `src/importacion/inception_xmi.py` (esquema aprobado), uniendo por el manifest opaco
     (`privado/manifest_opaco.csv`), no por el nombre.
  3. `calcular_acuerdo`: κ de Fleiss con cuatro, κ de Cohen por pareja (6), α de Krippendorff con MASI para destinatarios,
     en dos pasos (`acuerdo_dos_pasos`), y la tabla de desacuerdos para adjudicar por mayoría de 3 de 4 (los empates 2–2 y
     los casos sin mayoría van al tutor).

Los resultados se escriben en `--salida` (por defecto `data/annotations/piloto_v3`, fuera de Git). No se imprime texto de fragmentos.
Con `--diagnostico` calcula con lo disponible (entregas incompletas o de menos de cuatro) y marca TODAS las salidas «NO DEFINITIVO»
(en `<salida>/NO_DEFINITIVO/`); sin él, exige las cuatro entregas completas y dice exactamente qué documentos faltan.
Uso:  python -m src.analysis.recepcion_piloto --usuarios usuarios.json --entregas CARPETA --huellas HUELLAS.json \
          --manifest-opaco manifest_opaco.csv --documentos para_subir [--salida data/annotations/piloto_v3]
Salida: 0 todo bien; 1 alguna entrega con problemas (no se calcula nada); 2 error de uso.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

from .. import guard
from ..agreement.acuerdo import acuerdo_dos_pasos, informe_acuerdo_dos_pasos, normalizar_destinatarios, tabla_desacuerdos, _canonico
from ..annotation.registro_anotaciones import datos_acuerdo_aprobado
from ..importacion.inception_xmi import ESTADO_TERMINADO, importar

RAIZ = Path(__file__).resolve().parents[2]
CODIGOS = ("A1", "A2", "A3", "A4")
MINIMO_MAYORIA = 3                      # mayoría de 3 de 4 (aprobada el 2026-11-09)


class EntregaInvalida(ValueError):
    pass


# Regla general (decisión de la investigadora, 2026-11-10): para el acuerdo y el gold cuentan SOLO las anotaciones del usuario del anotador según el mapa A1–A4; las de la cuenta de
# administración se EXCLUYEN (no hacen fallar la recepción: son un aviso de desviación del protocolo y se informan aparte). Las de cualquier otro usuario siguen siendo una falla.
USUARIOS_EXCLUIDOS = ("admin",)


def es_excluido(usuario: str) -> bool:
    return str(usuario).strip().lower() in USUARIOS_EXCLUIDOS


def leer_proyecto(datos: bytes) -> tuple[dict, str]:
    """`exportedproject.json` como (dict, codificación): UTF-8 y, si falla la decodificación, cp1252 (decisión de la investigadora, 2026-11-11: algunas instalaciones de INCEpTION corren con la codificación de
    Windows y exportan el JSON en cp1252). Un byte sin definir en cp1252 o un JSON inválido siguen siendo un error (ValueError). Solo cambia cómo se LEE el archivo: huellas, capas, tagsets y estados se verifican igual."""
    try:
        return json.loads(datos.decode("utf-8")), "utf-8"
    except UnicodeDecodeError:
        return json.loads(datos.decode("cp1252")), "cp1252"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def cargar_huellas(ruta: Path) -> dict[str, str]:
    """{nombre_opaco: sha256} de `HUELLAS.json`."""
    return dict(json.loads(Path(ruta).read_text(encoding="utf-8"))["archivos"])


def cargar_manifest_opaco(ruta: Path) -> dict[str, str]:
    """{nombre_opaco: frag_id} de `manifest_opaco.csv` (privado: nunca va a los anotadores)."""
    with Path(ruta).open(encoding="utf-8-sig", newline="") as f:
        return {r["nombre_opaco"]: r["frag_id"] for r in csv.DictReader(f)}


def examinar_entrega(zip_ruta: Path, usuario: str, huellas: dict[str, str]) -> dict:
    """Examina un export sin leer textos (solo nombres, `exportedproject.json` y resumen de bytes de `source/*`).
    Devuelve {"bloqueantes": [...], "sin_anotar": [nombres], "sin_terminar": [nombres], "terminados": [nombres]}:
      - bloqueantes: problemas que impiden usar la entrega (ZIP dañado, anotaciones de otro usuario que no sea `admin`, documentos que no son del piloto o con otra huella...);
      - sin_anotar: documentos del piloto en los que el usuario no tiene anotación;
      - sin_terminar: documentos con anotación del usuario pero sin el estado FINISHED;
      - terminados: documentos del piloto anotados y FINISHED."""
    res = {"bloqueantes": [], "sin_anotar": [], "sin_terminar": [], "terminados": []}
    bloq = res["bloqueantes"]
    try:
        z = zipfile.ZipFile(zip_ruta)
    except (zipfile.BadZipFile, OSError):
        bloq.append(f"{Path(zip_ruta).name}: no es un ZIP válido o llegó incompleto")
        return res
    with z:
        nombres = z.namelist()
        if z.testzip() is not None:
            bloq.append("el ZIP está dañado (falla la prueba de integridad)")
        peligrosas = [n for n in nombres if n.startswith("/") or ".." in n.split("/") or "\\" in n]
        if peligrosas:
            bloq.append(f"rutas peligrosas en el ZIP: {peligrosas[:3]}")
            return res
        if "exportedproject.json" not in nombres:
            bloq.append("falta exportedproject.json: no es un «Export backup archive»")
            return res
        try:
            proyecto, codificacion = leer_proyecto(z.read("exportedproject.json"))
        except ValueError:
            bloq.append("exportedproject.json no se puede leer")
            return res
        res["codificacion_proyecto"] = codificacion
        ajenos: set[str] = set()
        anotados: set[str] = set()
        excluidos_docs: set[str] = set()
        for n in nombres:
            p = n.split("/")
            if len(p) == 3 and p[0] in ("annotation", "annotation_ser") and p[2]:
                autor = p[2].rsplit(".", 1)[0]          # el usuario puede llevar puntos (p. ej. nombre.apellido)
                if autor == "INITIAL_CAS":
                    continue
                if autor == usuario:
                    anotados.add(p[1])
                elif es_excluido(autor):
                    excluidos_docs.add(p[1])
                else:
                    ajenos.add(autor)
        if ajenos:
            bloq.append(f"hay anotaciones de otros usuarios: {sorted(ajenos)} (solo se admite «{usuario}»; las de admin se excluyen)")
        if any(n.startswith(("curation/", "curation_ser/")) and not n.endswith("/") for n in nombres):
            bloq.append("hay documentos curados: la entrega debe traer solo la anotación del anotador")
        fuente = {n.split("/", 1)[1]: n for n in nombres if n.startswith("source/") and not n.endswith("/")}
        faltan, sobran = sorted(set(huellas) - set(fuente)), sorted(set(fuente) - set(huellas))
        if faltan:
            bloq.append(f"faltan {len(faltan)} documentos del piloto en source/: {faltan}")
        if sobran:
            bloq.append(f"sobran {len(sobran)} documentos que no son del piloto: {sobran}")
        distintos = sorted(d for d in set(fuente) & set(huellas) if sha256_bytes(z.read(fuente[d])) != huellas[d])
        if distintos:
            bloq.append(f"{len(distintos)} documentos con huella distinta a HUELLAS.json: {distintos}")
        estados_excluidos = {d["name"] for d in proyecto.get("annotation_documents", []) if es_excluido(d.get("user", ""))}
        otros = {d["user"] for d in proyecto.get("annotation_documents", [])} - {usuario} - {d["user"] for d in proyecto.get("annotation_documents", []) if es_excluido(d.get("user", ""))}
        res["excluidos"] = {"usuarios": list(USUARIOS_EXCLUIDOS), "documentos_con_archivo": len(excluidos_docs), "documentos_con_estado": len(estados_excluidos)}
        if otros:
            bloq.append(f"exportedproject.json registra estados de otros usuarios: {sorted(otros)}")
        estados = {d["name"]: d.get("state") for d in proyecto.get("annotation_documents", []) if d.get("user") == usuario}
        res["sin_anotar"] = sorted(set(huellas) - anotados)
        res["terminados"] = sorted(d for d in huellas if d in anotados and estados.get(d) == ESTADO_TERMINADO)
        res["sin_terminar"] = sorted(d for d in huellas if d in anotados and estados.get(d) != ESTADO_TERMINADO)
    return res


def verificar_entrega(zip_ruta: Path, usuario: str, huellas: dict[str, str]) -> list[str]:
    """Lista de problemas (vacía si la entrega es aceptable y completa). Cuando faltan documentos, dice EXACTAMENTE cuáles
    (nombres opacos; el manifest privado los traduce a frag_id): los que no anotó y los anotados que no marcó como terminados."""
    ex = examinar_entrega(zip_ruta, usuario, huellas)
    problemas = list(ex["bloqueantes"])
    if ex["sin_anotar"]:
        problemas.append(f"el usuario «{usuario}» no anotó {len(ex['sin_anotar'])} de {len(huellas)} documentos: {ex['sin_anotar']}")
    if ex["sin_terminar"]:
        problemas.append(f"{len(ex['sin_terminar'])} documentos no están marcados como terminados (FINISHED): {ex['sin_terminar']}")
    return problemas


def _extraer(zip_ruta: Path, destino: Path) -> None:
    """Extrae el export SIN las anotaciones ni los estados de los usuarios excluidos (`admin`): el importador y el acuerdo solo ven al anotador."""
    with zipfile.ZipFile(zip_ruta) as z:
        nombres = z.namelist()
        for n in nombres:
            if n.startswith("/") or ".." in n.split("/"):
                raise EntregaInvalida(f"ruta peligrosa en el ZIP: {n}")

        def de_excluido(n: str) -> bool:
            p = n.split("/")
            return len(p) == 3 and p[0] in ("annotation", "annotation_ser") and bool(p[2]) and es_excluido(p[2].rsplit(".", 1)[0])
        z.extractall(destino, members=[n for n in nombres if not de_excluido(n)])
    ruta_proyecto = Path(destino) / "exportedproject.json"
    if ruta_proyecto.is_file():
        proyecto, codificacion = leer_proyecto(ruta_proyecto.read_bytes())
        if "annotation_documents" in proyecto:
            proyecto["annotation_documents"] = [d for d in proyecto["annotation_documents"] if not es_excluido(d.get("user", ""))]
        if codificacion != "utf-8" or "annotation_documents" in proyecto:
            ruta_proyecto.write_text(json.dumps(proyecto), encoding="utf-8")                    # la copia de trabajo siempre queda en UTF-8


def importar_entrega(zip_ruta: Path, usuario: str, manifest_opaco: Path, documentos: Path, *, fecha: str | None = None) -> tuple[list[dict], dict]:
    """Importa los registros (esquema aprobado) de un export con un solo usuario. `documentos` es `para_subir/` (los .txt opacos)."""
    nombre_a_frag = cargar_manifest_opaco(manifest_opaco)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _extraer(zip_ruta, tmp)
        man = tmp / "manifest_importacion.csv"
        with man.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frag_id", "nombre_documento"])
            w.writerows((frag, nombre) for nombre, frag in nombre_a_frag.items())
        registros, informe = importar(tmp, None, man, documentos, esquema="aprobado", fecha=fecha, estado="ANOTADO")
    return registros, informe


def resolver_por_mayoria(valores: dict[str, object], minimo: int = MINIMO_MAYORIA) -> tuple[object | None, str]:
    """Regla del piloto con cuatro (aprobada 2026-11-09): decide el valor con al menos `minimo` de los 4 anotadores; si no hay,
    el caso va al tutor (empate 2–2 o sin mayoría). Un valor None (el anotador no marcó obligación) cuenta como un valor propio."""
    cuentas = Counter(valores.values())
    valor, n = cuentas.most_common(1)[0]
    if valor is not None and n >= minimo:
        return valor, "mayoria"
    return None, "tutor"


def _texto(v) -> object:
    return _canonico(normalizar_destinatarios(v)) if isinstance(v, (set, frozenset)) else v


def tabla_adjudicacion(es: dict, tipo: dict, dest: dict, codigos=CODIGOS) -> pd.DataFrame:
    """Una fila por (fragmento, eje) con desacuerdo, y su resolución por mayoría de 3 de 4 o `tutor`. Ejes: es_obligacion; tipo y
    destinatario solo en los fragmentos donde `es_obligacion` quedó resuelto como «si» por mayoría. Columnas: unidad, eje, un valor
    por anotador, patron, resolucion («mayoria»/«tutor»), valor_resuelto, justificacion (rellena para mayoría; vacía para tutor), escalar_a_tutor."""
    filas = []
    resuelto_es = {}
    for u, vals in es.items():
        v, como = resolver_por_mayoria(vals)
        resuelto_es[u] = v
        if len(set(vals.values())) > 1:
            filas.append(_fila(u, "es_obligacion", vals, v, como, codigos))
    for eje, datos in (("tipo", tipo), ("destinatario", dest)):
        for u, vals in datos.items():
            if resuelto_es.get(u) != "si":
                continue
            vtxt = {a: _texto(x) for a, x in vals.items()}
            # solo cuenta como desacuerdo de tipo/destinatario si difieren entre quienes marcaron «si»; quien marcó «no» ya quedó en el eje es_obligacion
            if len({x for x in vtxt.values() if x is not None}) > 1:
                v, como = resolver_por_mayoria(vtxt)
                filas.append(_fila(u, eje, vtxt, v, como, codigos))
    cols = ["unidad", "eje", *codigos, "patron", "resolucion", "valor_resuelto", "justificacion", "escalar_a_tutor"]
    return pd.DataFrame(filas, columns=cols).sort_values(["eje", "unidad"]).reset_index(drop=True) if filas else pd.DataFrame(columns=cols)


def _fila(u, eje, vals, v, como, codigos):
    cuentas = sorted(Counter(vals.values()).values(), reverse=True)
    patron = " contra ".join(str(c) for c in cuentas)
    fila = {"unidad": u, "eje": eje, **{a: vals.get(a) for a in codigos}, "patron": patron, "resolucion": como, "valor_resuelto": v}
    if como == "mayoria":
        quienes = [a for a in codigos if vals.get(a) == v]
        fila.update(justificacion=f"mayoría de {len(quienes)} de {len(codigos)} ({', '.join(quienes)})", escalar_a_tutor=False)
    else:
        fila.update(justificacion=None, escalar_a_tutor=True)
    return fila


def calcular_acuerdo(anotaciones_por_codigo: dict[str, list[dict]], codigos=CODIGOS) -> dict:
    es, tipo, dest = datos_acuerdo_aprobado(anotaciones_por_codigo, esperados=list(codigos))
    resultado = acuerdo_dos_pasos(es, tipo, dest)
    return {"es_obligacion": es, "tipo": tipo, "destinatarios": dest, "acuerdo": resultado,
            "informe": informe_acuerdo_dos_pasos(resultado), "adjudicacion": tabla_adjudicacion(es, tipo, dest, codigos),
            "desacuerdos_es_obligacion": tabla_desacuerdos(es)}


def _ruta_entrega(entregas: Path, usuario: str) -> Path:
    """`<entregas>/entrega-<usuario>.zip` o, como la deja `recibir_entrega.py`, `<entregas>/<usuario>/entrega-<usuario>.zip`."""
    plana = Path(entregas) / f"entrega-{usuario}.zip"
    return plana if plana.is_file() else Path(entregas) / usuario / f"entrega-{usuario}.zip"


def _escribir_salida(r: dict, por_codigo: dict, salida: Path, *, diagnostico: bool, extra: dict | None = None) -> dict:
    """Escribe informe, tabla y resumen. En diagnóstico TODO queda marcado «NO DEFINITIVO» (prefijo del archivo, aviso en el texto,
    columna `estado` en la tabla y `definitivo: false` en el resumen)."""
    salida = Path(salida)
    pre = "NO_DEFINITIVO_" if diagnostico else ""
    aviso = "*** NO DEFINITIVO: diagnóstico con lo disponible; no sirve para decidir el acuerdo ni la adjudicación ***\n\n" if diagnostico else ""
    salida.mkdir(parents=True, exist_ok=True)
    (salida / f"{pre}acuerdo_informe.txt").write_text(aviso + r["informe"], encoding="utf-8")
    tabla = r["adjudicacion"].copy()
    if diagnostico:
        tabla.insert(0, "estado", "NO DEFINITIVO")
    tabla.to_csv(salida / f"{pre}tabla_desacuerdos.csv", index=False, encoding="utf-8-sig")
    ac = r["acuerdo"]
    resumen = {"estado": "NO DEFINITIVO" if diagnostico else "DEFINITIVO", "definitivo": not diagnostico,
               "n_fragmentos": len(r["es_obligacion"]), "n_registros_por_anotador": {c: len(v) for c, v in por_codigo.items()},
               "kappa_de_fleiss": {k: (None if v != v else v) for k, v in ac["kappa_de_fleiss"].items()},
               "n_valoraciones_por_unidad": ac["paso_1"]["fleiss"]["n_valoraciones_por_unidad"],
               "parejas_cohen_es_obligacion": len(ac["cohen_por_pareja"]["es_obligacion"]),
               "alpha_masi_destinatarios": ac["paso_2"]["alpha_masi_destinatarios"].get("alpha"),
               "fragmentos_paso_2": ac["paso_2"]["n_fragmentos"], "requiere_segunda_ronda": ac["requiere_segunda_ronda"],
               "desacuerdos": (r["adjudicacion"].groupby(["eje", "resolucion"]).size().rename("n").reset_index().to_dict("records") if len(r["adjudicacion"]) else []),
               "para_el_tutor": int(r["adjudicacion"].escalar_a_tutor.sum()) if len(r["adjudicacion"]) else 0, **(extra or {})}
    (salida / f"{pre}resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return resumen


def procesar(usuarios: dict[str, str], entregas: Path, huellas_json: Path, manifest_opaco: Path, documentos: Path, salida: Path,
             *, fecha: str | None = None, diagnostico: bool = False) -> dict:
    """Modo definitivo (por defecto): exige las cuatro entregas completas (62 documentos terminados cada una); si algo falla, lanza
    `EntregaInvalida` con los problemas por código (incluidos los documentos exactos que faltan) y no calcula.
    Modo `diagnostico=True`: calcula con lo disponible y lo marca todo «NO DEFINITIVO»: usa los anotadores con una entrega utilizable
    (sin problemas bloqueantes y con al menos un documento terminado; mínimo dos) y solo los fragmentos terminados por TODOS ellos;
    informa quién quedó fuera y por qué, y qué documentos le faltan a cada uno. Los resultados van a `<salida>/NO_DEFINITIVO/`."""
    if sorted(usuarios) != sorted(CODIGOS) or len(set(usuarios.values())) != len(CODIGOS):
        raise EntregaInvalida(f"se esperan los cuatro códigos {CODIGOS} con usuarios distintos")
    huellas = cargar_huellas(huellas_json)

    def ocultar(texto: str) -> str:
        """Los mensajes de error salen por consola y a veces se pegan en informes: el usuario real de INCEpTION se reemplaza por su código."""
        for c, u in usuarios.items():
            texto = texto.replace(u, c)
        return texto

    if not diagnostico:
        problemas = {}
        for cod, usuario in usuarios.items():
            ruta = _ruta_entrega(entregas, usuario)
            p = verificar_entrega(ruta, usuario, huellas) if ruta.is_file() else [f"no existe {ruta.name}"]
            if p:
                problemas[cod] = p
        if problemas:
            raise EntregaInvalida(ocultar(json.dumps(problemas, ensure_ascii=False)))
        por_codigo = {}
        for cod, usuario in usuarios.items():
            regs, _ = importar_entrega(_ruta_entrega(entregas, usuario), usuario, manifest_opaco, documentos, fecha=fecha)
            por_codigo[cod] = [{**r, "annotator_id": cod} for r in regs]          # desde aquí solo códigos: el usuario real no sale del importador
        return _escribir_salida(calcular_acuerdo(por_codigo), por_codigo, salida, diagnostico=False)

    excluidos: dict[str, list[str]] = {}
    cobertura: dict[str, dict] = {}
    usables: dict[str, tuple[str, Path]] = {}
    for cod, usuario in usuarios.items():
        ruta = _ruta_entrega(entregas, usuario)
        if not ruta.is_file():
            excluidos[cod] = [f"no existe {ruta.name}"]
            continue
        ex = examinar_entrega(ruta, usuario, huellas)
        cobertura[cod] = {"terminados": len(ex["terminados"]), "sin_anotar": ex["sin_anotar"], "sin_terminar": ex["sin_terminar"]}
        if ex["bloqueantes"]:
            excluidos[cod] = ex["bloqueantes"]
        elif not ex["terminados"]:
            excluidos[cod] = ["no tiene ningún documento terminado"]
        else:
            usables[cod] = (usuario, ruta)
    if len(usables) < 2:
        raise EntregaInvalida(ocultar(json.dumps({"diagnostico": "se necesitan al menos dos entregas utilizables", "excluidos": excluidos}, ensure_ascii=False)))
    registros = {}
    for cod, (usuario, ruta) in usables.items():
        regs, _ = importar_entrega(ruta, usuario, manifest_opaco, documentos, fecha=fecha)
        registros[cod] = [{**r, "annotator_id": cod} for r in regs]
    comunes = set.intersection(*({r["frag_id"] for r in regs} for regs in registros.values()))
    if not comunes:
        raise EntregaInvalida(ocultar(json.dumps({"diagnostico": "los anotadores utilizables no tienen ningún fragmento terminado en común", "excluidos": excluidos}, ensure_ascii=False)))
    por_codigo = {c: [r for r in regs if r["frag_id"] in comunes] for c, regs in registros.items()}
    r = calcular_acuerdo(por_codigo, codigos=tuple(sorted(usables)))
    extra = {"anotadores_incluidos": sorted(usables), "anotadores_excluidos": {c: [ocultar(m) for m in ms] for c, ms in excluidos.items()}, "fragmentos_comunes": len(comunes),
             "cobertura_por_anotador": cobertura, "aviso": "NO DEFINITIVO: calculado con lo disponible"}
    return _escribir_salida(r, por_codigo, Path(salida) / "NO_DEFINITIVO", diagnostico=True, extra=extra)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--usuarios", type=Path, required=True, help="JSON privado {\"A1\": \"usuario\", ...} (fuera del repositorio)")
    ap.add_argument("--entregas", type=Path, required=True, help="carpeta con entrega-<usuario>.zip de los cuatro")
    ap.add_argument("--huellas", type=Path, required=True, help="privado/HUELLAS.json del piloto v3")
    ap.add_argument("--manifest-opaco", type=Path, required=True, help="privado/manifest_opaco.csv")
    ap.add_argument("--documentos", type=Path, required=True, help="para_subir/ (los .txt opacos)")
    ap.add_argument("--salida", type=Path, default=RAIZ / "data" / "annotations" / "piloto_v3")
    ap.add_argument("--fecha", help="fecha ISO de entrega (el XMI no trae la de anotación)")
    ap.add_argument("--diagnostico", action="store_true", help="calcula con lo disponible (entregas incompletas o de menos de cuatro) y marca todo «NO DEFINITIVO»")
    ap.add_argument("--registro-accesos", type=Path, help="reports/test_access.log del repositorio principal (en un worktree el de aquí no es el real)")
    a = ap.parse_args(argv)
    if a.registro_accesos:
        guard.RUTA_LOG = a.registro_accesos
    guard.autorizar_test("piloto, paso 2: acuerdo entre los cuatro anotadores (kappa de Fleiss, Cohen por pareja, alfa MASI); solo cifras agregadas, admin excluido, sin texto de fragmentos en pantalla", "piloto_acuerdo")
    try:
        usuarios = json.loads(a.usuarios.read_text(encoding="utf-8"))
        resumen = procesar(usuarios, a.entregas, a.huellas, a.manifest_opaco, a.documentos, a.salida, fecha=a.fecha, diagnostico=a.diagnostico)
    except EntregaInvalida as e:
        print("ENTREGAS NO ACEPTADAS:", e, file=sys.stderr)
        return 1
    print(json.dumps(resumen, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
