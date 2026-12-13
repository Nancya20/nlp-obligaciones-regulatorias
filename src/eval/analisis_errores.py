"""Análisis de errores por instancia (Fase 12 del plan maestro, sección 5).

Diferencia con `metricas.py`: ese módulo reduce todo a conteos agregados [TP, FP, FN] por clase -- aquí, en
cambio, CADA fragmento o span queda etiquetado con su tipo de error concreto, para poder listarlos, agruparlos
por causa y que una persona registre observación y validación -- exactamente lo que pide la Fase 12: "Módulo
para falsos positivos, falsos negativos, clasificación incorrecta, extracción parcial, sujeto incorrecto, plazo
incorrecto, categoría incorrecta y errores atribuibles a OCR. Registro de causa, observación y validación
humana; agrupación por tipo de error."

Reutiliza el emparejamiento por IoU ya usado en `metricas.py::conteos_tarea_b` (mismo criterio geométrico, aquí
a nivel de instancia en vez de solo el conteo agregado) y las listas de clases ya definidas en
`src/annotation/registro_anotaciones.py`, para no mantener dos catálogos de la misma taxonomía.

Este módulo NO clasifica obligaciones ni decide ground truth: solo compara una predicción ya hecha (de
cualquier estrategia: reglas, RAG, fine-tuning) contra un gold ya existente, y clasifica el TIPO de discrepancia.
Sin datos reales todavía -- se prueba con casos sintéticos verificables a mano (Fase 5 sigue en curso); se corre
contra resultados reales cuando exista el comparador de la Fase 10.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Sequence

import pandas as pd

from src.annotation.registro_anotaciones import CLASES_TAREA_A, TIPOS_SPAN_TAREA_B
from src.eval.metricas import _iou

TIPOS_ERROR_TAREA_A = ("ACIERTO", "ERROR_CLASIFICACION")
TIPOS_ERROR_TAREA_B = ("ACIERTO", "EXTRACCION_PARCIAL", "FALSO_POSITIVO", "FALSO_NEGATIVO",
                        "SUJETO_INCORRECTO", "PLAZO_INCORRECTO")
_CAMPOS_OBLIGATORIOS_REGISTRO = ("frag_id", "tipo_error", "fecha_registro")


class RegistroErrorInvalido(ValueError):
    pass


# ------------------------------------------------------------------ Tarea A: clasificación deóntica
def clasificar_errores_tarea_a(
    frag_ids: Sequence[str], y_true: Sequence[str], y_pred: Sequence[str],
    cat_true: Sequence[str | None] | None = None, cat_pred: Sequence[str | None] | None = None,
) -> pd.DataFrame:
    """Un renglón por fragmento: `tipo_error` (ACIERTO | ERROR_CLASIFICACION) sobre el tipo deóntico. Si se pasan
    las categorías temáticas, agrega `categoria_incorrecta` (bool) aparte -- es una dimensión independiente del
    tipo deóntico (sección 3.1 del plan: "nunca mezclada con el tipo deóntico"), así que su error no se reporta
    como un tercer valor de `tipo_error`, sino como una columna propia."""
    n = len(frag_ids)
    if not (len(y_true) == len(y_pred) == n):
        raise ValueError("frag_ids, y_true y y_pred deben tener el mismo largo")
    faltantes = {v for v in (*y_true, *y_pred) if v not in CLASES_TAREA_A}
    if faltantes:
        raise ValueError(f"clase(s) fuera de CLASES_TAREA_A: {sorted(faltantes)}")
    filas = []
    for i in range(n):
        acierto = y_true[i] == y_pred[i]
        fila = {
            "frag_id": frag_ids[i], "real": y_true[i], "predicha": y_pred[i],
            "tipo_error": "ACIERTO" if acierto else "ERROR_CLASIFICACION",
        }
        if cat_true is not None and cat_pred is not None:
            ct, cp = cat_true[i], cat_pred[i]
            fila["categoria_incorrecta"] = bool(ct is not None and cp is not None and ct != cp)
        filas.append(fila)
    return pd.DataFrame(filas)


# ------------------------------------------------------------------ Tarea B: elementos por span
def clasificar_errores_tarea_b(frag_id: str, gold: Sequence[tuple], pred: Sequence[tuple],
                                iou_min: float = 0.5) -> pd.DataFrame:
    """Emparejamiento voraz por IoU (igual criterio que `metricas.conteos_tarea_b`, aquí a nivel de instancia).
    Cada span de gold o de pred queda en exactamente un renglón, clasificado como:

      - ACIERTO: límites exactos.
      - EXTRACCION_PARCIAL: IoU >= `iou_min` pero límites no exactos.
      - SUJETO_INCORRECTO / PLAZO_INCORRECTO: emparejado (IoU >= iou_min) pero el atributo (`sujeto_tipo` /
        `periodicidad`) del span gold difiere del predicho.
      - FALSO_NEGATIVO: span de gold sin ningún pred emparejado (IoU < iou_min con todos).
      - FALSO_POSITIVO: span de pred sin ningún gold emparejado.

    `gold`/`pred`: listas de tuplas `(tipo, char_start, char_end)` o `(tipo, char_start, char_end,
    atributos_dict)` -- el cuarto elemento es opcional y solo se usa para SUJETO_INCORRECTO/PLAZO_INCORRECTO."""
    def _desempaquetar(spans):
        out = []
        for s in spans:
            if s[0] not in TIPOS_SPAN_TAREA_B:
                raise ValueError(f"tipo de span fuera de TIPOS_SPAN_TAREA_B: {s[0]!r}")
            out.append((s[0], s[1], s[2], s[3] if len(s) > 3 else {}))
        return out

    g = _desempaquetar(gold)
    p = _desempaquetar(pred)
    tipos = sorted({s[0] for s in (*g, *p)})
    filas: list[dict] = []
    for tipo in tipos:
        gs = [s for s in g if s[0] == tipo]
        ps = [s for s in p if s[0] == tipo]
        pares = sorted(
            ((_iou((gi[1], gi[2]), (pi[1], pi[2])), a, b) for a, gi in enumerate(gs) for b, pi in enumerate(ps)),
            reverse=True,
        )
        usados_g: set[int] = set()
        usados_p: set[int] = set()
        for iou, a, b in pares:
            if iou < iou_min or a in usados_g or b in usados_p:
                continue
            usados_g.add(a)
            usados_p.add(b)
            gi, pi = gs[a], ps[b]
            exacto = (gi[1], gi[2]) == (pi[1], pi[2])
            tipo_error = "ACIERTO" if exacto else "EXTRACCION_PARCIAL"
            if tipo == "SUJETO" and gi[3].get("sujeto_tipo") is not None and gi[3].get("sujeto_tipo") != pi[3].get("sujeto_tipo"):
                tipo_error = "SUJETO_INCORRECTO"
            elif tipo == "PLAZO" and gi[3].get("periodicidad") is not None and gi[3].get("periodicidad") != pi[3].get("periodicidad"):
                tipo_error = "PLAZO_INCORRECTO"
            filas.append({"frag_id": frag_id, "tipo": tipo, "tipo_error": tipo_error,
                          "gold_offsets": (gi[1], gi[2]), "pred_offsets": (pi[1], pi[2]), "iou": iou})
        for a, gi in enumerate(gs):
            if a not in usados_g:
                filas.append({"frag_id": frag_id, "tipo": tipo, "tipo_error": "FALSO_NEGATIVO",
                              "gold_offsets": (gi[1], gi[2]), "pred_offsets": None, "iou": 0.0})
        for b, pi in enumerate(ps):
            if b not in usados_p:
                filas.append({"frag_id": frag_id, "tipo": tipo, "tipo_error": "FALSO_POSITIVO",
                              "gold_offsets": None, "pred_offsets": (pi[1], pi[2]), "iou": 0.0})
    return pd.DataFrame(filas, columns=["frag_id", "tipo", "tipo_error", "gold_offsets", "pred_offsets", "iou"])


# ------------------------------------------------------------------ atribución a OCR
def atribuir_origen(df_errores: pd.DataFrame, origen_por_frag: dict[str, str]) -> pd.DataFrame:
    """Agrega la columna `origen_ocr` (bool) uniendo por `frag_id` contra `origen_por_frag` (frag_id ->
    'nativo'|'ocr', el campo `texto_origen` del inventario, sección 3.2 del plan). Un `frag_id` sin origen
    conocido queda `None` -- no se asume 'nativo' por defecto: presentar como no-OCR un error que en realidad
    viene de un fragmento OCR sería el peor caso (sección 3.4: "un error [de OCR] que convierta 'no podrá' en
    'podrá' invierte la etiqueta")."""
    out = df_errores.copy()
    out["origen_ocr"] = out["frag_id"].map(
        lambda f: (origen_por_frag.get(f) == "ocr") if f in origen_por_frag else None
    )
    return out


# ------------------------------------------------------------------ agregación
def agrupar_por_tipo_error(df_errores: pd.DataFrame) -> pd.DataFrame:
    """Conteo por `tipo_error` (y por `origen_ocr` si la columna existe), de mayor a menor."""
    cols = ["tipo_error"] + (["origen_ocr"] if "origen_ocr" in df_errores.columns else [])
    return (
        df_errores.groupby(cols, dropna=False).size().reset_index(name="conteo")
        .sort_values("conteo", ascending=False).reset_index(drop=True)
    )


# ------------------------------------------------------------------ registro de causa/observación/validación humana
def nuevo_registro_error(frag_id: str, tipo_error: str, *, causa: str | None = None, observacion: str = "",
                          validado_humano: bool = False, fecha_registro: str | None = None) -> dict:
    """Construye y valida el registro de revisión humana de UN error ya clasificado (Fase 12: "registro de
    causa, observación y validación humana"). No decide el `tipo_error` -- eso lo hacen
    `clasificar_errores_tarea_a`/`_b`; esto es la anotación posterior de una persona sobre por qué ocurrió."""
    registro = {
        "frag_id": frag_id, "tipo_error": tipo_error, "causa": causa, "observacion": observacion,
        "validado_humano": validado_humano, "fecha_registro": fecha_registro or dt.date.today().isoformat(),
    }
    validar_registro_error(registro)
    return registro


def validar_registro_error(registro: dict) -> None:
    """Lanza `RegistroErrorInvalido` si `registro` no cumple el esquema. No modifica `registro`."""
    faltantes = set(_CAMPOS_OBLIGATORIOS_REGISTRO) - set(registro)
    if faltantes:
        raise RegistroErrorInvalido(f"faltan campos obligatorios: {sorted(faltantes)}")
    catalogo = (*TIPOS_ERROR_TAREA_A, *TIPOS_ERROR_TAREA_B)
    if registro["tipo_error"] not in catalogo:
        raise RegistroErrorInvalido(f"tipo_error debe ser uno de {catalogo}, no {registro['tipo_error']!r}")
    try:
        dt.date.fromisoformat(str(registro["fecha_registro"])[:10])
    except ValueError as e:
        raise RegistroErrorInvalido(f"fecha_registro no es una fecha ISO válida: {registro['fecha_registro']!r}") from e


# ------------------------------------------------------------------ exportación
def exportar_analisis_errores(df_errores: pd.DataFrame, destino: Path, nombre: str) -> dict[str, Path]:
    """Escribe `<nombre>_detalle.csv` (un renglón por error) y `<nombre>_resumen.csv` (agrupado por
    `tipo_error`) en `destino`. Devuelve las rutas escritas."""
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    ruta_detalle = destino / f"{nombre}_detalle.csv"
    ruta_resumen = destino / f"{nombre}_resumen.csv"
    df_errores.to_csv(ruta_detalle, index=False, encoding="utf-8-sig")
    agrupar_por_tipo_error(df_errores).to_csv(ruta_resumen, index=False, encoding="utf-8-sig")
    return {"detalle": ruta_detalle, "resumen": ruta_resumen}
