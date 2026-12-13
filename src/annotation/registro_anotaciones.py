"""Esquema de una anotación individual (Fase 5 del plan, sección 5): valida y construye un registro de anotación
humana por fragmento y anotador, con los campos que el plan exige registrar: `annotator_id`, `fecha_anotacion`,
`estado` (`PENDIENTE`/`ANOTADO`/`EN_CONFLICTO`/`VALIDADO`), `version`, `fuente_etiqueta`
(`HUMANA`/`SUGERENCIA_IA`/`ADJUDICADA`).

Este módulo NO genera etiquetas ni decide nada: solo valida la FORMA de lo que ya anotó una persona (o, para
preanotación, un LLM marcado `fuente_etiqueta="SUGERENCIA_IA"` — nunca presentado como humana; regla no negociable
del plan). Tampoco persiste nada: la exportación real desde INCEpTION (WebAnno TSV → estos registros) queda como
pendiente (`docs/PENDIENTES_TESIS.md`), porque no hay ninguna anotación real todavía que exportar.
"""
from __future__ import annotations

import datetime as dt
from typing import Mapping, Sequence

CLASES_TAREA_A = ("OBLIGACION", "PROHIBICION", "PERMISO", "POTESTAD", "CONSTITUTIVA", "NINGUNA")
TIPOS_SPAN_TAREA_B = ("SUJETO", "ACCION", "OBJETO", "CONDICION", "PLAZO", "EXCEPCION")
CATEGORIAS_TEMATICAS = ("REPORTE", "CALIDAD", "INFRAESTRUCTURA", "MERCADOS_COMPETENCIA")
SUJETO_TIPOS = ("regulado", "autoridad")                  # atributo del span SUJETO (regla R6, aprobada 2026-09-22)
ESTADOS = ("PENDIENTE", "ANOTADO", "EN_CONFLICTO", "VALIDADO")
FUENTES_ETIQUETA = ("HUMANA", "SUGERENCIA_IA", "ADJUDICADA")
CLASES_CON_SPANS = ("OBLIGACION", "PROHIBICION")          # Tarea B solo aplica a estas (sección 3.1 del plan)
# Esquema APROBADO por el tutor (2026-11-02): es_obligacion + pares (tipo, destinatario); sin «otro»; destinatario vacío permitido.
ES_OBLIGACION_VALORES = ("si", "no")
TIPOS_NORMATIVOS = ("mandato", "prohibicion", "habilitacion")
DESTINATARIOS = ("operador", "regulador", "usuario_final")
SUBTIPOS_NO_OBLIGACION = ("constitutiva",)                # solo con es_obligacion = no
_CAMPOS_OBLIGATORIOS_APROBADO = ("frag_id", "annotator_id", "fecha_anotacion", "estado", "version", "fuente_etiqueta", "es_obligacion")
_CAMPOS_OBLIGATORIOS = ("frag_id", "annotator_id", "fecha_anotacion", "tipo_deontico", "estado", "version", "fuente_etiqueta")


class AnotacionInvalida(ValueError):
    pass


def validar_decision_aprobada(decision: dict) -> None:
    """Valida el contenido de una anotación o adjudicación del esquema APROBADO: `{"es_obligacion": "si"|"no",
    "subtipo_no_obligacion": None|"constitutiva", "pares": [{"tipo": ..., "destinatario": None|...}, ...]}`.
      - `es_obligacion = si`: al menos un par; cada par con `tipo` (mandato, prohibicion, habilitacion) y `destinatario` vacío (None) o uno de
        operador, regulador, usuario_final; sin pares repetidos; sin subtipo.
      - `es_obligacion = no`: sin pares; subtipo opcional y solo `constitutiva`.
    No existe el valor «otro». Lanza `AnotacionInvalida`."""
    if not isinstance(decision, dict):
        raise AnotacionInvalida(f"la decisión debe ser un objeto con es_obligacion y pares, no {decision!r}")
    es = decision.get("es_obligacion")
    if es not in ES_OBLIGACION_VALORES:
        raise AnotacionInvalida(f"es_obligacion debe ser una de {ES_OBLIGACION_VALORES}, no {es!r}")
    subtipo, pares = decision.get("subtipo_no_obligacion"), decision.get("pares") or []
    if not isinstance(pares, list):
        raise AnotacionInvalida("pares debe ser una lista")
    if es == "no":
        if pares:
            raise AnotacionInvalida("es_obligacion = no no admite pares (tipo, destinatario)")
        if subtipo is not None and subtipo not in SUBTIPOS_NO_OBLIGACION:
            raise AnotacionInvalida(f"subtipo_no_obligacion debe ser una de {SUBTIPOS_NO_OBLIGACION} o vacío, no {subtipo!r}")
        return
    if subtipo is not None:
        raise AnotacionInvalida("subtipo_no_obligacion solo se admite con es_obligacion = no")
    if not pares:
        raise AnotacionInvalida("es_obligacion = si exige al menos un par (tipo, destinatario)")
    vistos = set()
    for p in pares:
        if not isinstance(p, dict) or set(p) - {"tipo", "destinatario"}:
            raise AnotacionInvalida(f"cada par es un objeto con tipo y destinatario solamente, no {p!r}")
        if p.get("tipo") not in TIPOS_NORMATIVOS:
            raise AnotacionInvalida(f"tipo debe ser uno de {TIPOS_NORMATIVOS}, no {p.get('tipo')!r}")
        if p.get("destinatario") is not None and p["destinatario"] not in DESTINATARIOS:
            raise AnotacionInvalida(f"destinatario debe ser uno de {DESTINATARIOS} o vacío (None), no {p['destinatario']!r}")
        clave = (p["tipo"], p.get("destinatario"))
        if clave in vistos:
            raise AnotacionInvalida(f"par repetido: {clave}")
        vistos.add(clave)


def _validar_anotacion_aprobada(registro: dict) -> None:
    faltantes = set(_CAMPOS_OBLIGATORIOS_APROBADO) - set(registro)
    if faltantes:
        raise AnotacionInvalida(f"faltan campos obligatorios: {sorted(faltantes)}")
    if "tipo_deontico" in registro:
        raise AnotacionInvalida("un registro del esquema aprobado no lleva tipo_deontico (esquema antiguo de 6 clases)")
    for campo in ("frag_id", "annotator_id", "version"):
        if not isinstance(registro[campo], str) or not registro[campo].strip():
            raise AnotacionInvalida(f"{campo} debe ser un identificador no vacío")
    if registro["estado"] not in ESTADOS:
        raise AnotacionInvalida(f"estado debe ser uno de {ESTADOS}, no {registro['estado']!r}")
    if registro["fuente_etiqueta"] not in FUENTES_ETIQUETA:
        raise AnotacionInvalida(f"fuente_etiqueta debe ser una de {FUENTES_ETIQUETA}, no {registro['fuente_etiqueta']!r}")
    if not isinstance(registro.get("observaciones", ""), str):
        raise AnotacionInvalida("observaciones debe ser texto")
    validar_decision_aprobada(registro)
    try:
        dt.date.fromisoformat(str(registro["fecha_anotacion"])[:10])
    except ValueError as e:
        raise AnotacionInvalida(f"fecha_anotacion no es una fecha ISO válida: {registro['fecha_anotacion']!r}") from e


def validar_anotacion(registro: dict) -> None:
    """Lanza `AnotacionInvalida` si `registro` no cumple el esquema de la Fase 5. No modifica `registro`.
    Un registro con `es_obligacion` (no vacío) es del esquema APROBADO (`validar_decision_aprobada`); sin él, del esquema antiguo de 6 clases."""
    if not isinstance(registro, dict):
        raise AnotacionInvalida("la anotación debe ser un objeto")
    if registro.get("es_obligacion") is not None:             # una fila exportada del esquema antiguo trae es_obligacion = None
        return _validar_anotacion_aprobada(registro)
    faltantes = set(_CAMPOS_OBLIGATORIOS) - set(registro)
    if faltantes:
        raise AnotacionInvalida(f"faltan campos obligatorios: {sorted(faltantes)}")
    for campo in ("frag_id", "annotator_id", "version"):
        if not isinstance(registro[campo], str) or not registro[campo].strip():
            raise AnotacionInvalida(f"{campo} debe ser un identificador no vacío")
    if registro["tipo_deontico"] not in CLASES_TAREA_A:
        raise AnotacionInvalida(f"tipo_deontico debe ser uno de {CLASES_TAREA_A}, no {registro['tipo_deontico']!r}")
    if registro["estado"] not in ESTADOS:
        raise AnotacionInvalida(f"estado debe ser uno de {ESTADOS}, no {registro['estado']!r}")
    if registro["fuente_etiqueta"] not in FUENTES_ETIQUETA:
        raise AnotacionInvalida(f"fuente_etiqueta debe ser una de {FUENTES_ETIQUETA}, no {registro['fuente_etiqueta']!r}")
    if registro["fuente_etiqueta"] == "SUGERENCIA_IA" and not str(registro.get("annotator_id", "")).strip():
        raise AnotacionInvalida("una SUGERENCIA_IA debe declarar igual un origen en annotator_id (p. ej. el nombre del modelo)")
    cat = registro.get("categoria_tematica")
    if cat is not None and cat not in CATEGORIAS_TEMATICAS:
        raise AnotacionInvalida(f"categoria_tematica debe ser una de {CATEGORIAS_TEMATICAS} o None, no {cat!r}")
    spans = registro.get("spans", [])
    if not isinstance(spans, list) or any(not isinstance(s, dict) for s in spans):
        raise AnotacionInvalida("spans debe ser una lista de objetos")
    if spans and registro["tipo_deontico"] not in CLASES_CON_SPANS:
        raise AnotacionInvalida(f"spans (Tarea B) solo se anotan en fragmentos {CLASES_CON_SPANS}, no en {registro['tipo_deontico']!r}")
    sujeto_implicito = registro.get("sujeto_implicito")
    if sujeto_implicito is not None and type(sujeto_implicito) is not bool:
        raise AnotacionInvalida("sujeto_implicito debe ser booleano o None")
    if sujeto_implicito and any(s.get("tipo") == "SUJETO" for s in spans):
        raise AnotacionInvalida("sujeto_implicito=True es incompatible con un span SUJETO anotado (R5/R7: si el sujeto es implícito, no se anota SUJETO)")
    for s in spans:
        if s.get("tipo") not in TIPOS_SPAN_TAREA_B:
            raise AnotacionInvalida(f"tipo de span debe ser uno de {TIPOS_SPAN_TAREA_B}, no {s.get('tipo')!r}")
        if not (type(s.get("char_start")) is int and type(s.get("char_end")) is int and 0 <= s["char_start"] < s["char_end"]):
            raise AnotacionInvalida(f"offsets de span inválidos: {s}")
        sujeto_tipo = s.get("sujeto_tipo")
        if sujeto_tipo is not None:
            if s["tipo"] != "SUJETO":
                raise AnotacionInvalida(f"sujeto_tipo solo aplica a spans tipo=SUJETO (R6), no a {s['tipo']!r}")
            if sujeto_tipo not in SUJETO_TIPOS:
                raise AnotacionInvalida(f"sujeto_tipo debe ser uno de {SUJETO_TIPOS}, no {sujeto_tipo!r}")
        if s.get("periodicidad") is not None:
            if s["tipo"] != "PLAZO" or not isinstance(s["periodicidad"], str):
                raise AnotacionInvalida("periodicidad es texto y solo aplica a PLAZO")
    orden = sorted(spans, key=lambda s: (s["char_start"], s["char_end"]))
    if any(a["char_end"] > b["char_start"] for a, b in zip(orden, orden[1:])):
        raise AnotacionInvalida("los spans no pueden duplicarse ni solaparse (Overlap=None en INCEpTION)")
    try:
        dt.date.fromisoformat(str(registro["fecha_anotacion"])[:10])
    except ValueError as e:
        raise AnotacionInvalida(f"fecha_anotacion no es una fecha ISO válida: {registro['fecha_anotacion']!r}") from e


def validar_con_texto(registro: dict, texto: str) -> None:
    """Valida forma y límites contra el texto original, sin normalizarlo ni inferir etiquetas."""
    validar_anotacion(registro)
    if not isinstance(texto, str) or not texto:
        raise AnotacionInvalida("texto original vacío o inválido")
    for span in registro.get("spans", []):
        if span["char_end"] > len(texto):
            raise AnotacionInvalida("span fuera del texto original")


def nueva_anotacion(frag_id: str, annotator_id: str, tipo_deontico: str, *, estado: str = "ANOTADO", version: str = "v1",
                    fuente_etiqueta: str = "HUMANA", categoria_tematica: str | None = None, observaciones: str = "",
                    spans: list[dict] | None = None, sujeto_implicito: bool | None = None,
                    fecha_anotacion: str | None = None) -> dict:
    """Construye y valida un registro de anotación (`AnotacionInvalida` si no cumple el esquema). No lo persiste:
    el almacenamiento/consolidación por fragmento queda para cuando exista un flujo real de exportación desde
    INCEpTION (`docs/PENDIENTES_TESIS.md`). `sujeto_implicito` (reglas R5/R7) y `sujeto_tipo` por span (regla R6,
    dentro de cada dict de `spans`) son los dos atributos nuevos aprobados 2026-09-22."""
    registro = {"frag_id": frag_id, "annotator_id": annotator_id, "fecha_anotacion": fecha_anotacion or dt.date.today().isoformat(),
                "tipo_deontico": tipo_deontico, "categoria_tematica": categoria_tematica, "observaciones": observaciones,
                "spans": spans or [], "sujeto_implicito": sujeto_implicito, "estado": estado, "version": version,
                "fuente_etiqueta": fuente_etiqueta}
    validar_anotacion(registro)
    return registro


def nueva_anotacion_aprobada(frag_id: str, annotator_id: str, es_obligacion: str, *, pares: list[dict] | None = None,
                             subtipo_no_obligacion: str | None = None, observaciones: str = "", estado: str = "ANOTADO",
                             version: str = "v1", fuente_etiqueta: str = "HUMANA", fecha_anotacion: str | None = None) -> dict:
    """Registro del esquema aprobado, validado (`AnotacionInvalida` si no cumple)."""
    registro = {"frag_id": frag_id, "annotator_id": annotator_id, "fecha_anotacion": fecha_anotacion or dt.date.today().isoformat(),
                "es_obligacion": es_obligacion, "subtipo_no_obligacion": subtipo_no_obligacion, "pares": list(pares or []),
                "observaciones": observaciones, "estado": estado, "version": version, "fuente_etiqueta": fuente_etiqueta}
    validar_anotacion(registro)
    return registro


def datos_acuerdo_aprobado(anotaciones_por_anotador: Mapping[str, Sequence[dict]], *, esperados: Sequence[str] | None = None,
                           asignacion: Mapping[str, Sequence[str]] | None = None) -> tuple[dict, dict, dict]:
    """De `{anotador: [registros del esquema aprobado]}` a `(es_obligacion, tipo, destinatarios)`, las tres entradas de
    `src/agreement/acuerdo.py::acuerdo_dos_pasos`, todas `{frag_id: {anotador: valor_o_None}}`. Mismas comprobaciones que
    `a_datos_por_anotador` (esperados, asignación, mismos fragmentos, sin repetidos) sobre `es_obligacion`.
      - `es_obligacion`: «si» / «no».
      - `tipo`: el CONJUNTO de tipos de los pares del fragmento, como texto canónico (p. ej. «habilitacion+mandato»); None si es «no».
        INTERPRETACIÓN pendiente de confirmar con el tutor: con varios pares por fragmento, el κ de tipo compara el conjunto completo
        de tipos (acuerdo exacto), no cada par por separado.
      - `destinatarios`: el conjunto de destinatarios de los pares (None dentro del conjunto = destinatario vacío); None si es «no».
    Los registros se validan (`validar_anotacion`)."""
    for registros in anotaciones_por_anotador.values():
        for r in registros:
            if "es_obligacion" not in r:
                raise AnotacionInvalida(f"{r.get('frag_id')}: registro del esquema antiguo, no del aprobado")
            validar_anotacion(r)
    es = a_datos_por_anotador(anotaciones_por_anotador, campo="es_obligacion", esperados=esperados, asignacion=asignacion)
    por_reg = {(a, r["frag_id"]): r for a, regs in anotaciones_por_anotador.items() for r in regs}
    tipo: dict[str, dict] = {}
    dest: dict[str, dict] = {}
    for frag, vals in es.items():
        tipo[frag], dest[frag] = {}, {}
        for a, v in vals.items():
            r = por_reg.get((a, frag))
            if v is None or r is None or r["es_obligacion"] != "si":
                tipo[frag][a] = dest[frag][a] = None
            else:
                tipo[frag][a] = "+".join(sorted({p["tipo"] for p in r["pares"]}))
                dest[frag][a] = frozenset(p.get("destinatario") for p in r["pares"])
    return es, tipo, dest


def a_secuencias_tarea_a(anotaciones_a: Sequence[dict], anotaciones_b: Sequence[dict]) -> tuple[list[str], list[str], list[str]]:
    """De dos listas de registros (mismo `frag_id` en el mismo orden, un anotador por lista) a `(y1, y2, frag_ids)`,
    listos para `src/agreement/acuerdo.py::kappa_cohen_por_clase`/`matriz_confusion_anotadores`/`listar_desacuerdos`.
    Lanza `AnotacionInvalida` si las dos listas no cubren exactamente los mismos fragmentos en el mismo orden."""
    ids_a = [r["frag_id"] for r in anotaciones_a]
    ids_b = [r["frag_id"] for r in anotaciones_b]
    if ids_a != ids_b:
        raise AnotacionInvalida("las dos listas de anotaciones deben cubrir los mismos frag_id, en el mismo orden")
    return [r["tipo_deontico"] for r in anotaciones_a], [r["tipo_deontico"] for r in anotaciones_b], ids_a


def a_datos_por_anotador(anotaciones_por_anotador: Mapping[str, Sequence[dict]], campo: str = "tipo_deontico", *,
                         esperados: Sequence[str] | None = None, asignacion: Mapping[str, Sequence[str]] | None = None
                         ) -> dict[str, dict[str, str | None]]:
    """Generaliza `a_secuencias_tarea_a` a N anotadores: de `{anotador: [registros]}` a `{frag_id: {anotador: valor_o_None}}`,
    la entrada de `src/agreement/acuerdo.py` (`alpha_krippendorff_nominal`, `kappa_fleiss`, `kappa_cohen_por_pareja`,
    `tabla_desacuerdos`). `campo` es la columna del registro que se compara (por defecto `tipo_deontico`).
    Un anotador que no anotó un fragmento queda como None.

    Comprobaciones (lanzan `AnotacionInvalida`, nunca se corrigen en silencio):
      - un `frag_id` repetido dentro de un mismo anotador;
      - un registro sin `campo`;
      - `esperados`: el conjunto de anotadores debe ser exactamente ese (p. ej. los tres del piloto; un `admin` inesperado falla);
      - `asignacion` ({frag_id: (anotador, ...)}, el gold con parejas rotativas): cada fragmento lo anota exactamente su
        pareja asignada, y no hay fragmentos fuera de la asignación;
      - sin `asignacion`, todos los anotadores deben cubrir los mismos fragmentos (el piloto: los tres anotan lo mismo)."""
    anotadores = sorted(anotaciones_por_anotador)
    if esperados is not None and set(anotadores) != set(esperados):
        raise AnotacionInvalida(f"anotadores presentes {anotadores} distintos de los esperados {sorted(esperados)}")
    datos: dict[str, dict[str, str | None]] = {}
    cubiertos: dict[str, set[str]] = {}
    for a in anotadores:
        vistos: set[str] = set()
        for r in anotaciones_por_anotador[a]:
            f = r["frag_id"]
            if f in vistos:
                raise AnotacionInvalida(f"{a}: frag_id repetido ({f})")
            if campo not in r or r[campo] is None:
                raise AnotacionInvalida(f"{a}: el registro de {f} no tiene `{campo}`")
            vistos.add(f)
            datos.setdefault(f, {})[a] = r[campo]
        cubiertos[a] = vistos
    if asignacion is not None:
        fuera = sorted(set(datos) - set(asignacion))
        if fuera:
            raise AnotacionInvalida(f"fragmentos anotados que no están en la asignación (p. ej. {fuera[:3]})")
        for f, pareja in asignacion.items():
            quienes = {a for a in anotadores if f in cubiertos[a]}
            if quienes != set(pareja):
                raise AnotacionInvalida(f"{f}: lo anotaron {sorted(quienes)}, la asignación es {sorted(pareja)}")
    else:
        todos = set().union(*cubiertos.values()) if cubiertos else set()
        for a in anotadores:
            if cubiertos[a] != todos:
                raise AnotacionInvalida(f"{a} no cubre los mismos fragmentos que los demás (faltan {len(todos - cubiertos[a])})")
    for f in datos:
        for a in anotadores:
            datos[f].setdefault(a, None)
    return datos


def a_spans_tarea_b(anotaciones: Sequence[dict]) -> dict[str, list[tuple[str, int, int]]]:
    """De una lista de registros de UN anotador a `{frag_id: [(tipo, char_start, char_end), ...]}`, la forma que
    espera `src/agreement/acuerdo.py::alpha_krippendorff_spans` para CADA anotador (se combinan por fuera:
    `{frag_id: {"A": a_spans_tarea_b(anot_a)[frag_id], "B": a_spans_tarea_b(anot_b)[frag_id]}}`)."""
    return {r["frag_id"]: [(s["tipo"], s["char_start"], s["char_end"]) for s in (r.get("spans") or [])] for r in anotaciones}
