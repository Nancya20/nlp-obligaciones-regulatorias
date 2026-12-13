"""Corrida de un brazo (Z, F o R) con un modelo sobre una lista de fragmentos.

Garantías:
  - Salida estructurada VALIDADA (`esquema.validar_salida`): si no valida, reintenta como máximo `max_reintentos_de_validacion` (2) veces y luego la
    predicción es SIN_PREDICCION (con el motivo). Un rechazo por política del modelo también es SIN_PREDICCION; no hay respaldo en otro modelo.
  - Caché en disco por (modelo, versión de configuración, brazo, frag_id): lo ya hecho no se vuelve a pagar. Las entradas SIN_PREDICCION también se cachean
    (con `reintentar_sin_prediccion=True` se vuelven a pedir).
  - Reanudable: si la red falla más allá de los reintentos, la corrida se interrumpe con `CorridaInterrumpida`; al volver a correrla continúa donde quedó (la caché
    tiene todo lo terminado).
  - Control de gasto: se verifica el tope ANTES de cada llamada; el costo real de cada llamada (incluidos los reintentos) queda en `gasto.jsonl`.
  - Cada predicción guarda la huella de la configuración usada, el modelo exacto devuelto, los tokens, el costo, la latencia y, en R, lo recuperado.
Nunca abre test ni gold: recibe los fragmentos ya elegidos y no sabe de splits.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from . import cache as cache_mod
from .clientes import ErrorTransitorio
from .config import Config
from .esquema import ESQUEMA_JSON, SalidaInvalida, validar_salida
from .gasto import ControlGasto, TopeExcedido, costo_llamada
from .prompts import construir_prompt

SIN_PREDICCION = "SIN_PREDICCION"


class CorridaInterrumpida(RuntimeError):
    def __init__(self, motivo: str, hechos: int):
        super().__init__(f"corrida interrumpida ({motivo}) tras {hechos} fragmentos nuevos; vuelva a correrla para reanudar")
        self.motivo, self.hechos = motivo, hechos


def _llamar_con_reintentos_de_red(cliente, sistema, usuario, esperas, dormir):
    for i in range(len(esperas) + 1):
        try:
            return cliente.llamar(sistema, usuario, ESQUEMA_JSON)
        except ErrorTransitorio:
            if i == len(esperas):
                raise
            dormir(esperas[i])


def predecir_uno(cfg: Config, modelo: str, brazo: str, fila, cliente, control: ControlGasto, indice=None, dormir=time.sleep, esperas=None) -> dict:
    """Una predicción completa (con reintentos de validación). `fila` tiene frag_id, doc_id, texto y, opcionalmente, grupo."""
    params = cfg.modelo(modelo)
    comun = cfg.parametros["comun"]
    esperas = comun["espera_reintento_red_s"] if esperas is None else esperas
    recuperados = []
    if cfg.brazo(brazo)["contexto"]:
        if indice is None:
            raise ValueError("el brazo R necesita un índice de recuperación")
        grupo = getattr(fila, "grupo", None)
        recuperados = indice.recuperar(fila.texto, fila.doc_id, None if pd.isna(grupo) else int(grupo))
    sistema, usuario = construir_prompt(cfg, brazo, fila.texto, recuperados)
    entrada = {"frag_id": fila.frag_id, "doc_id": fila.doc_id, "modelo": modelo, "brazo": brazo, "version_config": cfg.huella_de(modelo, brazo), "config": cfg.version,
               "huella_config_archivos": cfg.huella, "recuperados": [{k: r[k] for k in ("frag_id", "similitud", "sha256")} for r in recuperados],
               "prediccion": SIN_PREDICCION, "motivo_sin_prediccion": None, "intentos": 0, "tokens_entrada": 0, "tokens_salida": 0, "costo_usd": 0.0,
               "latencia_s": 0.0, "modelo_exacto": None}
    ultimo_error = None
    for intento in range(1, int(comun["max_reintentos_de_validacion"]) + 2):
        control.verificar()
        r = _llamar_con_reintentos_de_red(cliente, sistema, usuario, esperas, dormir)
        costo = costo_llamada(params["precios"], r.tokens_entrada, r.tokens_salida, r.tokens_entrada_en_cache)
        control.registrar(modelo=modelo, brazo=brazo, frag_id=fila.frag_id, tokens_entrada=r.tokens_entrada, tokens_salida=r.tokens_salida, costo=costo, intento=intento,
                          latencia_s=r.latencia_s)
        entrada.update(intentos=intento, modelo_exacto=r.modelo_exacto, tokens_entrada=entrada["tokens_entrada"] + r.tokens_entrada,
                       tokens_salida=entrada["tokens_salida"] + r.tokens_salida, costo_usd=round(entrada["costo_usd"] + costo, 6),
                       latencia_s=round(entrada["latencia_s"] + r.latencia_s, 3))
        if r.rechazo:
            entrada["motivo_sin_prediccion"] = "rechazo del modelo (política)"
            return entrada
        try:
            d = validar_salida(r.texto, fila.texto)
        except SalidaInvalida as e:
            ultimo_error = str(e)
            continue
        entrada["prediccion"] = d
        return entrada
    entrada["motivo_sin_prediccion"] = f"salida inválida tras {entrada['intentos']} intentos: {ultimo_error}"
    return entrada


def correr(cfg: Config, modelo: str, brazo: str, fragmentos: pd.DataFrame, cliente, cache: cache_mod.CacheDisco, control: ControlGasto, *, indice=None,
           reintentar_sin_prediccion: bool = False, dormir=time.sleep, esperas=None) -> list[dict]:
    """Devuelve la lista de entradas (una por fragmento, en orden de frag_id). Lanza `TopeExcedido` o `CorridaInterrumpida` si hay que parar; lo hecho queda en caché."""
    huella = cfg.huella_de(modelo, brazo)
    salida, nuevos = [], 0
    for fila in fragmentos.sort_values("frag_id").itertuples():
        k = cache_mod.clave(modelo, huella, brazo, fila.frag_id)
        previo = cache.obtener(k)
        if previo is not None and not (reintentar_sin_prediccion and previo["prediccion"] == SIN_PREDICCION):
            salida.append({**previo, "desde_cache": True})
            continue
        try:
            entrada = predecir_uno(cfg, modelo, brazo, fila, cliente, control, indice, dormir, esperas)
        except ErrorTransitorio as e:
            raise CorridaInterrumpida(str(e), nuevos) from e
        except TopeExcedido:
            raise
        cache.guardar(k, entrada)
        nuevos += 1
        salida.append({**entrada, "desde_cache": False})
    return salida


def exportar(resultados: list[dict], ruta: Path) -> None:
    """JSONL de predicciones en el formato de `metricas_aprobado` (decisión o SIN_PREDICCION) más la procedencia."""
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    with Path(ruta).open("w", encoding="utf-8") as f:
        for r in resultados:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
