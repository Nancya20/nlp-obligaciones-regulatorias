"""Importador de anotaciones desde el export UIMA CAS XMI de INCEpTION al JSONL que consume
`src/dataset/materializar_dataset.py --anotaciones`.

No usa WebAnno TSV ni el formato de import de tagsets (otra cosa, ver `docs/decisiones/herramienta_anotacion.md`).
Lee con dkpro-cassis (Apache-2.0). Un documento de INCEpTION = un fragmento; el `frag_id` se recupera SOLO por
`manifest_documentos.csv` (`src/annotation/exportar_documentos_inception.py`), nunca parseando el nombre.

Disposición de entrada (VERIFICADA con un export real de INCEpTION 36.5, «Export project» de un proyecto con dos documentos):
`annotation/<documento>/<usuario>.zip`, y cada ZIP trae `<usuario>.xmi` + `TypeSystem.xml` (el TypeSystem viaja DENTRO de cada
ZIP; no hace falta pasarlo aparte). `annotation/<documento>/INITIAL_CAS.zip` es el estado inicial y se ignora; `annotation_ser/`
(serialización binaria de UIMA) también. La curación debería estar en `curation/<documento>/CURATION_USER.zip` (se marca
`fuente_etiqueta=ADJUDICADA`): ESO NO SE PUDO VERIFICAR, el export real no tenía curación. También se acepta el árbol suelto
`<raiz>/<documento>/<usuario>.xmi` (sin verificar contra un export real; requiere `--typesystem`). Si no se encuentra ningún
archivo de anotación se lanza `ImportacionInvalida`, nunca se devuelve un resultado vacío en silencio.

Estado del documento (VERIFICADO): vive en `exportedproject.json` (raíz del export), `annotation_documents[{name, user, state}]`, con
`state = FINISHED` cuando el anotador marcó el documento como terminado; el XMI no lo trae. Si `exportedproject.json` está bajo la
raíz que se pasa, SOLO se importan las anotaciones FINISHED (el resto se informa en `no_terminadas`, no se importa) y una
anotación sin entrada en el JSON se rechaza. Sin ese archivo (árbol suelto) no se puede filtrar y el informe lo dice.

Usuario `admin`: se RECHAZA por defecto (en el piloto real nadie debe anotar con la cuenta de administración). Solo con
`permitir_admin=True` / `--permitir-admin`, para exports de prueba.

Qué NO hace: no promueve a VALIDADO por su cuenta (`--estado`, por defecto ANOTADO: validar es decisión humana),
no elige entre anotadores, no infiere etiquetas, no corrige offsets. Un fragmento sin capa de clasificación
queda en el informe como `sin_anotar` y no genera registro. Si algo no cuadra (texto distinto al original,
dos clasificaciones en un documento, span fuera de rango) lanza `ImportacionInvalida`.

Esquema `aprobado` (decisiones del tutor, 2026-11-02): capa `ExtraccionObligacion` (una por documento: `es_obligacion` si/no,
`subtipo_no_obligacion` opcional solo con `no`, `observaciones`) y capa `ClasificacionObligacion` (una instancia por par con
`tipo` y `destinatario`; el destinatario puede quedar VACÍO y se lee como None). Con `es_obligacion = si` debe haber al menos un
par, cada par con `tipo`; con `no` no puede haber pares. El registro lleva `es_obligacion`, `subtipo_no_obligacion`,
`observaciones` y `pares` (ordenados por tipo y destinatario, para que no dependan del orden de la pantalla). Estos registros NO
los acepta aún `materializar_dataset` (exige `tipo_deontico`).

Multi-etiqueta (tipo × destinatario): la feature `tipo` y la de destinatario pueden ser de valor múltiple
(StringArray) o simples; el registro siempre lleva `tipos` y `destinatarios` como listas. Con `esquema="vigente"`
(6 clases, una sola) además se escribe `tipo_deontico` y se valida con `validar_con_texto`. Con
`esquema="multietiqueta"` no se valida contra las 6 clases (la taxonomía nueva no está aprobada) y esos registros
NO los acepta aún `materializar_dataset`, que exige `tipo_deontico`.

Los nombres de capa/feature son configurables (`ConfigCapas`); las capas se localizan por sufijo del nombre del
tipo (`webanno.custom.<Capa>`). La disposición de carpetas, el nombre de los tipos (`webanno.custom.<Capa>`), los valores simples (no StringArray) y el destinatario
vacío (el atributo no aparece en el XMI) están contrastados con un export real; la curación, no.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import functools
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

from cassis import load_cas_from_xmi, load_typesystem

from ..annotation.registro_anotaciones import AnotacionInvalida, validar_con_texto

USUARIO_CURACION = "CURATION_USER"
IGNORADOS = {"INITIAL_CAS"}
USUARIOS_DE_PRUEBA = {"admin"}       # cuenta de administración de INCEpTION: solo válida en pruebas, nunca en el piloto real
ESTADO_TERMINADO = "FINISHED"        # estado de `annotation_documents` en exportedproject.json (el XMI no trae el estado)


class ImportacionInvalida(ValueError):
    pass


@dataclass(frozen=True)
class ConfigCapas:
    capa_clasificacion: str = "ClasificacionDeontica"
    capa_span: str = "ElementoObligacion"
    f_tipo: str = "tipo"
    f_destinatario: str | None = None          # None: la capa vigente no tiene destinatario
    f_categoria: str = "categoria_tematica"
    f_observaciones: str = "observaciones"
    f_sujeto_implicito: str = "sujeto_implicito"
    f_span_tipo: str = "tipo"
    f_periodicidad: str = "periodicidad"
    f_sujeto_tipo: str = "sujeto_tipo"
    capa_extraccion: str = "ExtraccionObligacion"      # solo esquema «aprobado»
    f_es_obligacion: str = "es_obligacion"
    f_subtipo: str = "subtipo_no_obligacion"


CONFIG_APROBADA = ConfigCapas(capa_clasificacion="ClasificacionObligacion", f_destinatario="destinatario")


def _tipo_por_sufijo(typesystem, capa: str) -> str:
    hallados = [t for t in typesystem.get_types() if t.name == capa or t.name.endswith("." + capa)]
    if len(hallados) != 1:
        raise ImportacionInvalida(f"capa {capa!r}: se esperaba exactamente 1 tipo en el TypeSystem, hay {len(hallados)}")
    return hallados[0].name


def _valores(fs, feature: str | None) -> list[str]:
    """Lista de valores de una feature simple o de valor múltiple; vacío si no existe o no tiene valor."""
    if feature is None:
        return []
    v = getattr(fs, feature, None)
    if v is None:
        return []
    if hasattr(v, "elements"):
        v = v.elements or []
    if isinstance(v, str):
        v = [v]
    out = [str(x).strip() for x in v if x is not None and str(x).strip()]
    if len(set(out)) != len(out):
        raise ImportacionInvalida(f"valores repetidos en {feature!r}: {out}")
    return out


def _uno(fs, feature: str) -> str | None:
    v = _valores(fs, feature)
    if len(v) > 1:
        raise ImportacionInvalida(f"{feature!r} admite un solo valor, hay {v}")
    return v[0] if v else None


def _booleano(valor: str | None, feature: str) -> bool | None:
    if valor is None:
        return None
    if valor not in ("true", "false"):
        raise ImportacionInvalida(f"{feature!r} debe ser 'true'/'false', no {valor!r}")
    return valor == "true"


def convertir_cas(cas, *, frag_id: str, annotator_id: str, cfg: ConfigCapas, texto_original: str, fecha: str,
                  estado: str, version: str, fuente: str, esquema: str, resoluciones: list | None = None) -> dict | None:
    """Un CAS -> un registro de anotación, o None si el documento no tiene clasificación (sin anotar)."""
    if cas.sofa_string != texto_original:
        raise ImportacionInvalida(f"{frag_id}: el texto del CAS no coincide con el del fragmento original")
    ts = cas.typesystem
    if esquema == "aprobado":
        return _convertir_aprobado(cas, ts, frag_id=frag_id, annotator_id=annotator_id, cfg=cfg, fecha=fecha, estado=estado,
                                   version=version, fuente=fuente, resoluciones=resoluciones)
    clasif = list(cas.select(_tipo_por_sufijo(ts, cfg.capa_clasificacion)))
    if not clasif:
        return None
    if len(clasif) > 1:
        raise ImportacionInvalida(f"{frag_id}: {len(clasif)} clasificaciones del mismo anotador (se espera una)")
    c = clasif[0]
    tipos = _valores(c, cfg.f_tipo)
    if not tipos:
        raise ImportacionInvalida(f"{frag_id}: clasificación sin {cfg.f_tipo!r}")
    spans = []
    for s in sorted(cas.select(_tipo_por_sufijo(ts, cfg.capa_span)), key=lambda a: (a.begin, a.end)):
        tipo = _uno(s, cfg.f_span_tipo)
        if tipo is None:
            raise ImportacionInvalida(f"{frag_id}: span sin {cfg.f_span_tipo!r}")
        span = {"tipo": tipo, "char_start": int(s.begin), "char_end": int(s.end)}
        sujeto_tipo = _uno(s, cfg.f_sujeto_tipo)
        periodicidad = _uno(s, cfg.f_periodicidad)
        if sujeto_tipo is not None:
            span["sujeto_tipo"] = sujeto_tipo
        if periodicidad is not None:
            span["periodicidad"] = periodicidad
        spans.append(span)
    registro = {"frag_id": frag_id, "annotator_id": annotator_id, "fecha_anotacion": fecha, "estado": estado,
                "version": version, "fuente_etiqueta": fuente, "tipos": tipos,
                "destinatarios": _valores(c, cfg.f_destinatario), "categoria_tematica": _uno(c, cfg.f_categoria),
                "observaciones": _uno(c, cfg.f_observaciones) or "", "spans": spans,
                "sujeto_implicito": _booleano(_uno(c, cfg.f_sujeto_implicito), cfg.f_sujeto_implicito)}
    if esquema == "vigente":
        if len(tipos) != 1:
            raise ImportacionInvalida(f"{frag_id}: el esquema vigente admite una sola clase, hay {tipos}")
        registro["tipo_deontico"] = tipos[0]
        try:
            validar_con_texto(registro, texto_original)
        except AnotacionInvalida as e:
            raise ImportacionInvalida(f"{frag_id}: {e}") from e
    elif esquema == "multietiqueta":
        for s in spans:
            if not (0 <= s["char_start"] < s["char_end"] <= len(texto_original)):
                raise ImportacionInvalida(f"{frag_id}: span fuera del texto: {s}")
    else:
        raise ImportacionInvalida(f"esquema desconocido: {esquema!r}")
    return registro


def _resuelto(resoluciones: list | None, frag_id: str, regla: str) -> None:
    """Anota una resolución determinista aplicada antes de importar (reglas R4, R5 y R7 del plan de análisis, §10, aprobadas el 2026-11-11)."""
    if resoluciones is not None:
        resoluciones.append((frag_id, regla))


def _convertir_aprobado(cas, ts, *, frag_id, annotator_id, cfg, fecha, estado, version, fuente, resoluciones=None) -> dict | None:
    """Reglas deterministas que NO cambian la decisión del anotador (aprobadas por la investigadora el 2026-11-11, en este orden, antes de evaluar la consistencia): R4, un subtipo con es_obligacion = sí se ignora; R5, un par con tipo y destinatario vacíos se descarta; R7, los pares idénticos repetidos se colapsan en uno. Lo que queda (un sí sin pares con tipo, un no con pares con tipo, un par con destinatario pero sin tipo, etc.) sigue siendo un error que corrige el anotador."""
    extracciones = list(cas.select(_tipo_por_sufijo(ts, cfg.capa_extraccion)))
    pares_fs = list(cas.select(_tipo_por_sufijo(ts, cfg.capa_clasificacion)))
    if not extracciones:
        if pares_fs:
            raise ImportacionInvalida(f"{frag_id}: hay pares (tipo, destinatario) pero no hay {cfg.f_es_obligacion!r}")
        return None
    if len(extracciones) > 1:
        raise ImportacionInvalida(f"{frag_id}: {len(extracciones)} extracciones del mismo anotador (se espera una)")
    e = extracciones[0]
    es_obligacion = _uno(e, cfg.f_es_obligacion)
    if es_obligacion is None:
        return None                                           # capa creada pero sin marcar: sin anotar
    if es_obligacion not in ("si", "no"):
        raise ImportacionInvalida(f"{frag_id}: {cfg.f_es_obligacion!r} debe ser 'si' o 'no', no {es_obligacion!r}")
    subtipo = _uno(e, cfg.f_subtipo)
    if subtipo is not None and es_obligacion != "no":
        _resuelto(resoluciones, frag_id, "R4")                  # R4: el subtipo solo aplica a es_obligacion = no; con sí se ignora (es_obligacion no cambia)
        subtipo = None
    pares = []
    for f in pares_fs:
        tipo, destinatario = _uno(f, cfg.f_tipo), _uno(f, cfg.f_destinatario)   # destinatario vacío -> None (el atributo no aparece en el XMI): un par con tipo y destinatario vacío es VÁLIDO
        if tipo is None:
            if destinatario is None:
                _resuelto(resoluciones, frag_id, "R5")          # R5: par con tipo y destinatario vacíos -> se descarta
                continue
            raise ImportacionInvalida(f"{frag_id}: par sin {cfg.f_tipo!r} (destinatario {destinatario!r})")      # R6: destinatario sin tipo
        pares.append({"tipo": tipo, "destinatario": destinatario})
    pares.sort(key=lambda p: (p["tipo"], p["destinatario"] or ""))
    unicos = list({(p["tipo"], p["destinatario"]): p for p in pares}.values())
    if len(unicos) != len(pares):
        _resuelto(resoluciones, frag_id, "R7")                  # R7: pares idénticos repetidos -> se colapsan en uno
        pares = unicos
    if es_obligacion == "si" and not pares:
        raise ImportacionInvalida(f"{frag_id}: es_obligacion = si sin ningún par (tipo, destinatario)")
    if es_obligacion == "no" and pares:
        raise ImportacionInvalida(f"{frag_id}: es_obligacion = no con {len(pares)} par(es)")
    return {"frag_id": frag_id, "annotator_id": annotator_id, "fecha_anotacion": fecha, "estado": estado, "version": version,
            "fuente_etiqueta": fuente, "es_obligacion": es_obligacion, "subtipo_no_obligacion": subtipo,
            "observaciones": _uno(e, cfg.f_observaciones) or "", "pares": pares}


def cargar_manifest(ruta: Path) -> dict[str, dict]:
    with Path(ruta).open(encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))
    nombres = [r["nombre_documento"] for r in filas]
    if len(set(nombres)) != len(nombres):
        raise ImportacionInvalida("manifest con nombre_documento duplicado")
    return {r["nombre_documento"]: r for r in filas}


def _localizar(raiz: Path) -> list[tuple[str, str, Path]]:
    """(nombre_documento, usuario, ruta) de cada anotación bajo `raiz`: `<documento>/<usuario>.zip` (export real de 36.5) o
    `<documento>/<usuario>.xmi` (árbol suelto). Se ignora el estado inicial (`INITIAL_CAS`)."""
    return [(p.parent.name, p.stem, p) for p in sorted(Path(raiz).rglob("*")) if p.suffix in (".zip", ".xmi") and p.stem not in IGNORADOS]


@functools.lru_cache(maxsize=8)
def _typesystem_de(ts_xml: str):
    """Cada ZIP de INCEpTION trae el mismo TypeSystem.xml: se interpreta una sola vez por texto (62 documentos × 4 anotadores)."""
    return load_typesystem(ts_xml)


def _leer_cas(ruta: Path, typesystem: Path | None):
    """Carga un CAS desde un ZIP de INCEpTION (XMI + TypeSystem.xml dentro) o desde un .xmi suelto con `typesystem` aparte."""
    if ruta.suffix == ".zip":
        with zipfile.ZipFile(ruta) as z:
            nombres = set(z.namelist())
            if f"{ruta.stem}.xmi" not in nombres:
                raise ImportacionInvalida(f"{ruta}: el ZIP no contiene {ruta.stem}.xmi (contiene {sorted(nombres)})")
            ts_xml = Path(typesystem).read_text(encoding="utf-8") if typesystem else z.read("TypeSystem.xml").decode("utf-8")
            return load_cas_from_xmi(z.read(f"{ruta.stem}.xmi").decode("utf-8"), typesystem=_typesystem_de(ts_xml))
    if typesystem is None:
        raise ImportacionInvalida(f"{ruta}: un .xmi suelto necesita --typesystem")
    return load_cas_from_xmi(ruta.read_text(encoding="utf-8"), typesystem=load_typesystem(Path(typesystem).read_text(encoding="utf-8")))


def _estados_del_proyecto(raiz: Path) -> dict[tuple[str, str], str] | None:
    """{(documento, usuario): estado} de `exportedproject.json` bajo `raiz`, o None si no está (árbol suelto)."""
    ruta = raiz / "exportedproject.json"
    if not ruta.is_file():
        return None
    return {(d["name"], d["user"]): d.get("state") for d in json.loads(ruta.read_text(encoding="utf-8")).get("annotation_documents", [])}


def importar(raiz_export: Path, typesystem: Path | None, manifest: Path, documentos: Path, *, cfg: ConfigCapas | None = None,
             fecha: str | None = None, estado: str = "ANOTADO", version: str = "v1", esquema: str = "vigente",
             permitir_admin: bool = False) -> tuple[list[dict], dict]:
    """Devuelve (registros, informe). `documentos` es la carpeta con los .txt originales (texto de referencia).
    `typesystem` es opcional con ZIPs de INCEpTION (lo traen dentro)."""
    cfg = cfg or (CONFIG_APROBADA if esquema == "aprobado" else ConfigCapas())
    fecha = fecha or dt.date.today().isoformat()
    man = cargar_manifest(manifest)
    registros, sin_anotar, vistos = [], [], set()
    resueltas: list[dict] = []
    anotaciones = _localizar(Path(raiz_export))
    if not anotaciones:
        raise ImportacionInvalida(f"no se encontró ningún archivo de anotación (<documento>/<usuario>.zip o .xmi) bajo {raiz_export}")
    prohibidos = sorted({u for _, u, _ in anotaciones if u.lower() in USUARIOS_DE_PRUEBA}) if not permitir_admin else []
    if prohibidos:
        raise ImportacionInvalida(f"anotaciones del usuario {prohibidos}: la cuenta de administración no anota en el piloto real "
                                  "(use permitir_admin=True / --permitir-admin solo con exports de prueba)")
    estados = _estados_del_proyecto(Path(raiz_export))
    no_terminadas = []
    for doc, usuario, ruta in anotaciones:
        if estados is not None:
            if (doc, usuario) not in estados:
                raise ImportacionInvalida(f"{doc!r}/{usuario!r}: hay anotación pero no figura en exportedproject.json")
            if estados[(doc, usuario)] != ESTADO_TERMINADO:
                no_terminadas.append({"documento": doc, "annotator_id": usuario, "estado": estados[(doc, usuario)]})
                continue
        if doc not in man:
            raise ImportacionInvalida(f"documento {doc!r} no figura en el manifest")
        frag_id = man[doc]["frag_id"]
        if (frag_id, usuario) in vistos:
            raise ImportacionInvalida(f"{frag_id}: dos archivos del usuario {usuario!r}")
        vistos.add((frag_id, usuario))
        texto = (Path(documentos) / doc).read_text(encoding="utf-8")
        cas = _leer_cas(ruta, typesystem)
        fuente = "ADJUDICADA" if usuario == USUARIO_CURACION else "HUMANA"
        local: list = []
        r = convertir_cas(cas, frag_id=frag_id, annotator_id=usuario, cfg=cfg, texto_original=texto, fecha=fecha,
                          estado=estado, version=version, fuente=fuente, esquema=esquema, resoluciones=local)
        resueltas += [{"annotator_id": usuario, "frag_id": f, "regla": regla} for f, regla in local]
        if r is None:
            sin_anotar.append({"frag_id": frag_id, "annotator_id": usuario})
        else:
            registros.append(r)
    informe = {"n_registros": len(registros), "sin_anotar": sin_anotar, "no_terminadas": no_terminadas,
               "estado_inception": "FINISHED verificado con exportedproject.json" if estados is not None else "no verificado (sin exportedproject.json)", "esquema": esquema, "estado": estado,
               "por_anotador": {u: sum(1 for r in registros if r["annotator_id"] == u)
                                for u in sorted({r["annotator_id"] for r in registros})},
               "resoluciones_aplicadas": {k: sum(1 for x in resueltas if x["regla"] == k) for k in sorted({x["regla"] for x in resueltas})},
               "resoluciones_detalle": resueltas}
    return registros, informe


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--export", type=Path, required=True, help="carpeta con annotation/<documento>/<usuario>.zip (export de proyecto) o <documento>/<usuario>.xmi")
    ap.add_argument("--typesystem", type=Path, help="solo para .xmi sueltos; los ZIP de INCEpTION lo traen dentro")
    ap.add_argument("--manifest", type=Path, required=True, help="manifest_documentos.csv")
    ap.add_argument("--documentos", type=Path, required=True, help="carpeta documentos/ con los .txt originales")
    ap.add_argument("--salida", type=Path, required=True, help="JSONL de salida")
    ap.add_argument("--esquema", choices=("vigente", "multietiqueta", "aprobado"), default="aprobado")
    ap.add_argument("--estado", default="ANOTADO", help="VALIDADO solo tras validación humana explícita")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--permitir-admin", action="store_true", help="acepta anotaciones del usuario admin (SOLO exports de prueba)")
    ap.add_argument("--fecha", help="fecha ISO de anotación (el XMI no la trae); por defecto hoy")
    ap.add_argument("--f-destinatario", help="nombre de la feature de destinatario, si la capa la tiene")
    a = ap.parse_args()
    cfg = ConfigCapas(f_destinatario=a.f_destinatario) if a.esquema != "aprobado" else CONFIG_APROBADA
    registros, informe = importar(a.export, a.typesystem, a.manifest, a.documentos,
                                  cfg=cfg, fecha=a.fecha,
                                  estado=a.estado, version=a.version, esquema=a.esquema, permitir_admin=a.permitir_admin)
    a.salida.parent.mkdir(parents=True, exist_ok=True)
    a.salida.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in registros), encoding="utf-8")
    print(json.dumps(informe, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
