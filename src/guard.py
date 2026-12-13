"""Salvaguarda del test: el texto/etiquetas del periodo de test solo se leen con un propósito permitido.

- fase1_inventario: solo conteos y deduplicación de candidatos (no hay modelos ni etiquetas aún).
- fase2_muestreo: extracción de la muestra que irá a anotación (el gold nace aquí).
- piloto_acuerdo: paso 2 del piloto (decisión de la investigadora, 2026-11-11): cálculo del acuerdo entre los cuatro anotadores y diagnóstico de la consistencia de sus anotaciones; solo cifras agregadas, sin texto de fragmentos.
  Las dos entradas del 2026-11-11 21:23 del paso 2 usaron `fase1_inventario` porque este propósito aún no existía.
- gold_paquetes: armado de los paquetes del gold por anotador (aprobado por la investigadora, 2026-11-13): se leen los fragmentos de la muestra v4 de test que no están en el piloto SOLO para copiar sus bytes a archivos de
  `documentos/` con nombre opaco; sin leer ni imprimir texto. No abre el gold congelado.
- gold_control_formato: control temprano del gold sobre exports parciales de los anotadores (paso 1 y consistencia, por código; sin imprimir etiquetas ni texto); cada corrida real requiere aprobación previa de la investigadora. No abre el gold congelado.
- gold_acuerdo: acuerdo entre anotadores del gold por parejas rotativas y listas de adjudicación (lee las etiquetas del gold ANTES de congelarlo; por pantalla solo conteos y cifras); cada corrida real
  requiere aprobación previa de la investigadora. No abre el gold congelado.
- post_corte_dedup: deduplicación MinHash de los fragmentos de las normas posteriores al corte (lote adicional) contra el corpus, incluidos fragmentos de test, SOLO para calcular firmas
  (aprobado por la investigadora, 2026-11-14); por pantalla y en el informe salen conteos y splits, nunca texto. No abre el gold congelado.
- analisis_post_eval: análisis POSTERIORES a la corrida de la puerta 3 que leen ETIQUETAS (nunca texto) del gold congelado o del gold del post-corte, ya usadas o ya generadas (decisión de la investigadora, 2026-11-21): el «completo» por brazo,
  la evaluación descriptiva del post-corte y las tablas. Solo etiquetas: el texto de test se abre únicamente con `eval_final` en la corrida de la puerta 3 (la línea del 2026-11-20 23:42:32 usó `eval_final` porque este propósito aún no existía).
  Puede abrir el gold congelado (`gold=True`) como `eval_final`, pero no sirve para leer texto de test.
- analisis_errores_texto: lectura del TEXTO de los fragmentos que son error de los brazos pedidos, para el análisis de errores que escribe la investigadora (autorizado por ella, 2026-11-22): `src.evaluacion.errores_lectura`
  lee las etiquetas del gold congelado, las predicciones ya guardadas y el texto de esos fragmentos (de los paquetes de los anotadores, verificado con SHA-256) y los escribe SOLO en una carpeta privada FUERA del repositorio;
  no imprime texto ni etiquetas. Propósito exclusivo de esa herramienta, de una sola corrida, y se CIERRA después de generar el archivo (ver `PROPOSITOS_CERRADOS`).
- gold_experto: paquete de adjudicación experta de la investigadora (aprobado por ella, 2026-11-20, antes de abrir la prueba): se copian los bytes de los textos de los fragmentos NO unánimes en es_obligacion a archivos de `documentos/`
  con nombre opaco nuevo y orden aleatorio con semilla fija, sin votos, etiquetas ni indicios de los anotadores; y, cuando ella entrega, se lee su CSV para construir `gold_experto.json` (versión descriptiva del gold, fuera de la familia de Holm).
  Por pantalla solo conteos y huellas. No abre el gold congelado ni modifica `gold_final.json`.
- diagnostico_postcorte_texto: estadísticas AGREGADAS de normalización del texto del subconjunto posterior al corte (paquetes de los anotadores, SHA-256 verificado) para diagnosticar por qué los brazos locales predijeron «no» (ampliación del criterio registrada el 2026-11-21 10:31);
  una apertura declarada; por pantalla y en la salida solo cifras, nunca texto. No abre el gold congelado ni la prueba.
- diagnostico_camino_postcorte: diagnóstico del camino de código y del formato del post-corte (segunda ampliación del criterio, 2026-11-21 13:53): lee TEXTO del gold congelado y del post-corte SOLO para estadísticas agregadas y para correr los brazos locales (sin API); nunca abre etiquetas
  del gold ni compara con ellas; por pantalla y en la salida solo cifras. Una apertura declarada.
- registro_tardio: constancia, con la fecha del momento en que se registra (nunca retroactiva), de un acceso a texto del test o del gold que ocurrió SIN pasar por este guardián (decisión de la investigadora, 2026-11-17).
  No abre ningún dato: solo deja escrito qué se leyó, cuándo y por qué, y se enlaza a una entrada de la bitácora. No sustituye la regla: ninguna lectura de texto de test o gold fuera del guardián. No abre el gold congelado.
- Propósitos CERRADOS (decisión de la investigadora, 2026-11-22; ver `PROPOSITOS_CERRADOS`, con la fecha y hora de cada cierre): el 2026-11-22 11:31, `analisis_errores_texto`, `diagnostico_camino_postcorte` y `diagnostico_postcorte_texto`;
  el 2026-11-22 13:18, `eval_final` (la puerta 3 ya se corrió una vez) y los propósitos de las fases terminadas: `fase1_inventario`, `fase2_muestreo`, `fase6_dataset`, `piloto_acuerdo`, `gold_paquetes`, `gold_control_formato`,
  `gold_acuerdo`, `post_corte_dedup` y `gold_experto`. Siguen descritos arriba como historia de lo que hicieron, pero el guardián los rechaza con «propósito cerrado el <fecha y hora>» y deja la línea DENEGADO en el log.
  Quedan ABIERTOS solo `analisis_post_eval` (para contar la lectura de errores de la investigadora) y `registro_tardio`. Reabrir un propósito cerrado exige una decisión escrita y una entrada en la bitácora.
- eval_final: único propósito que puede abrir el test gold congelado (data/gold/test_*).
Cualquier otro propósito (entrenamiento, hiperparámetros, prompts, exploración) lanza TestAccessError.
Cada acceso queda registrado en reports/test_access.log.
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
RUTA_LOG = RAIZ / "reports" / "test_access.log"      # las pruebas lo redirigen (tests/conftest.py); nunca deben escribir aquí
RUTA_LOG_REAL = RUTA_LOG
PROPOSITOS_CANDIDATOS = {"fase1_inventario", "fase2_muestreo", "fase6_dataset", "piloto_acuerdo", "gold_paquetes", "gold_control_formato", "gold_acuerdo", "post_corte_dedup", "gold_experto", "registro_tardio", "analisis_post_eval", "diagnostico_postcorte_texto", "diagnostico_camino_postcorte", "analisis_errores_texto", "eval_final"}
PROPOSITOS_GOLD = {"eval_final", "analisis_post_eval", "diagnostico_camino_postcorte", "analisis_errores_texto"}
# Propósitos CERRADOS: {propósito: "fecha y hora del cierre"}. Un propósito cerrado se rechaza aunque siga en las listas de arriba (queda DENEGADO en el log): sirve para los propósitos de una sola corrida.
PROPOSITOS_CERRADOS: dict[str, str] = {
    "analisis_errores_texto": "2026-11-22 11:31",        # archivo de lectura de errores generado una sola vez (2026-11-22)
    "diagnostico_camino_postcorte": "2026-11-22 11:31",  # diagnóstico del post-corte cerrado por la investigadora (2026-11-21/22)
    "diagnostico_postcorte_texto": "2026-11-22 11:31",   # idem (diagnóstico de normalización)
    # 2026-11-22 (decisión de la investigadora): puerta 3 ya corrida una vez y fases terminadas; quedan abiertos solo analisis_post_eval y registro_tardio.
    "eval_final": "2026-11-22 13:18",
    "fase1_inventario": "2026-11-22 13:18",
    "fase2_muestreo": "2026-11-22 13:18",
    "fase6_dataset": "2026-11-22 13:18",
    "piloto_acuerdo": "2026-11-22 13:18",
    "gold_paquetes": "2026-11-22 13:18",
    "gold_control_formato": "2026-11-22 13:18",
    "gold_acuerdo": "2026-11-22 13:18",
    "post_corte_dedup": "2026-11-22 13:18",
    "gold_experto": "2026-11-22 13:18",
}


class TestAccessError(RuntimeError):
    __test__ = False   # pytest no debe intentar recolectarla como clase de pruebas


class RevisionVisualPendiente(RuntimeError):
    """Hay fragmentos leídos por OCR sin revisión visual humana."""


def exigir_revision_visual(fragmentos) -> None:
    """Precondición del muestreo del test gold: ningún fragmento con texto_origen == 'ocr' entra sin que la autora lo haya
    revisado contra el PDF original (un error de OCR que convierta "no podrá" en "podrá" invierte la etiqueta deóntica).
    `fragmentos`: DataFrame con las columnas texto_origen y revision_visual_ok."""
    import pandas as pd
    df = fragmentos if isinstance(fragmentos, pd.DataFrame) else pd.DataFrame(fragmentos)
    # Un texto "false"/"no" es truthy en Python: nunca constituye aprobación visual.
    import numpy as np
    ok = df["revision_visual_ok"].map(lambda v: isinstance(v, (bool, np.bool_)) and bool(v)) if "revision_visual_ok" in df else pd.Series(False, index=df.index)
    pendientes = df[(df["texto_origen"] == "ocr") & ~ok]
    if len(pendientes):
        raise RevisionVisualPendiente(f"{len(pendientes)} fragmento(s) OCR sin revisión visual humana: "
                                      f"{', '.join(map(str, pendientes['frag_id'].head(5)))}…")


def _log(recurso: str, proposito: str, ok: bool) -> None:
    ruta = Path(RUTA_LOG)
    if "PYTEST_CURRENT_TEST" in os.environ and ruta.resolve() == RUTA_LOG_REAL.resolve():
        raise RuntimeError("una prueba intentó escribir en el reports/test_access.log real: el registro de accesos al test es "
                           "evidencia de la tesis y solo lo escriben las corridas reales (tests/conftest.py lo redirige)")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "a", encoding="utf-8") as fh:
        fh.write(f"{dt.datetime.now().isoformat(timespec='seconds')}\t{'OK' if ok else 'DENEGADO'}\t{proposito}\t{recurso}\n")


def autorizar_test(recurso: str, proposito: str, gold: bool = False) -> None:
    permitidos = PROPOSITOS_GOLD if gold else PROPOSITOS_CANDIDATOS
    if proposito in PROPOSITOS_CERRADOS:
        _log(recurso, proposito, False)
        raise TestAccessError(f"propósito cerrado el {PROPOSITOS_CERRADOS[proposito]}: '{proposito}' ya no puede abrir el test")
    ok = proposito in permitidos
    _log(recurso, proposito, ok)
    if not ok:
        raise TestAccessError(
            f"Acceso al test ({'gold' if gold else 'candidatos'}) denegado para propósito '{proposito}'. "
            f"Permitidos: {sorted(permitidos)}. El test no se usa en desarrollo.")
