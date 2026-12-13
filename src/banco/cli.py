"""CLI del banco de experimentos.

  python -m src.banco.cli correr --modelo gpt-5.5 --brazo Z --dry-run            # flujo completo con respuestas falsas; no gasta ni llama a ninguna API
  python -m src.banco.cli correr --modelo claude-opus-5 --brazo F                 # LLAMADA REAL: solo con claves en .env y autorización de gasto de la investigadora
  python -m src.banco.cli verificar-acceso                                        # LLAMADA REAL mínima por modelo (centavos); exige claves y autorización
  python -m src.banco.cli estimar                                                 # costo estimado (no llama a nada)

Toda corrida real lleva el tope TOTAL del banco (60 USD acumulados en data/banco/gasto_global.jsonl, aviso a 25); `--tope-usd` añade un tope por corrida.

Solo la submuestra de validation sin copias (`--muestra val100`). **La corrida en test NO está habilitada**: no hay opción para pedirla; la investigadora la
autoriza por separado (y entonces pasa por `src.guard.autorizar_test`). Nunca abre gold.
Salidas en `--salida` (por defecto `data/banco/<config>/<modelo>_<brazo>/`, fuera de Git): `predicciones.jsonl`, `metricas.json`, `gasto.jsonl`; la caché en `data/banco/cache/`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from . import cache as cache_mod
from .clientes import CuentaSinCredito, ErrorTransitorio, crear_cliente
from .config import cargar
from .corrida import SIN_PREDICCION, CorridaInterrumpida, correr, exportar
from .gasto import ControlGasto, TopeExcedido
from .muestra import muestra_validacion, referencia_debil
from .rag import Indice, cargar_corpus

RAIZ = Path(__file__).resolve().parents[2]


def metricas(resultados: list[dict], muestra: pd.DataFrame) -> dict:
    """Métricas de `metricas_aprobado` contra la referencia DÉBIL (heurística traducida): es_obligacion y tipo, más tasa sin predicción, costo y latencia."""
    from ..eval.metricas_aprobado import evaluar_es_obligacion, evaluar_tipo, f1_binario, resumen_sin_prediccion
    ref = {r.frag_id: referencia_debil(r.heur_modal) for r in muestra.itertuples()}
    doc = dict(zip(muestra.frag_id, muestra.doc_id))
    ids = [r["frag_id"] for r in resultados]
    gold = [ref[i] for i in ids]
    pred = [SIN_PREDICCION if r["prediccion"] == SIN_PREDICCION else {k: r["prediccion"][k] for k in ("es_obligacion", "pares")} for r in resultados]
    grupos = [doc[i] for i in ids]
    es = evaluar_es_obligacion(gold, pred, grupos, n_boot=500)
    tipo = evaluar_tipo(gold, pred, grupos, n_boot=500)
    nuevos = [r for r in resultados if not r.get("desde_cache")]
    return {"referencia": "DÉBIL (heurística traducida al esquema aprobado); no es verdad humana", "n": len(resultados),
            "f1_es_obligacion": f1_binario(es), "tipo": tipo.to_dict("records"), "sin_prediccion": resumen_sin_prediccion(pred),
            "costo_usd_total": round(sum(r["costo_usd"] for r in resultados), 4), "costo_usd_llamadas_nuevas": round(sum(r["costo_usd"] for r in nuevos), 4),
            "latencia_media_s": round(sum(r["latencia_s"] for r in resultados) / max(1, len(resultados)), 3),
            "tokens_entrada": sum(r["tokens_entrada"] for r in resultados), "tokens_salida": sum(r["tokens_salida"] for r in resultados),
            "modelos_exactos": sorted({r["modelo_exacto"] for r in resultados if r["modelo_exacto"]}), "version_config": sorted({r["version_config"] for r in resultados})}


REGISTRO_GLOBAL = RAIZ / "data" / "banco" / "gasto_global.jsonl"


def crear_control(cfg, salida: Path, *, dry_run: bool, tope_usd: float | None = None, registro_global: Path | None = None) -> ControlGasto:
    """Control de gasto de una corrida. Las corridas REALES siempre llevan el tope total del banco (parametros.yaml: 60 USD, aviso a 25) acumulado entre corridas;
    el dry-run no gasta (su «costo» es de tokens falsos) y no escribe en el registro global."""
    if dry_run:
        return ControlGasto(tope_usd=tope_usd, registro=salida / "gasto.jsonl")
    g = cfg.parametros["gasto"]
    return ControlGasto(tope_usd=tope_usd, registro=salida / "gasto.jsonl", tope_total_usd=float(g["tope_total_usd"]), aviso_usd=float(g["aviso_usd"]),
                        registro_global=registro_global or REGISTRO_GLOBAL)


def cmd_correr(a) -> int:
    cfg = cargar(a.config)
    muestra = muestra_validacion()
    if a.n:
        muestra = muestra.sort_values("frag_id").head(a.n)
    salida = Path(a.salida) if a.salida else RAIZ / "data" / "banco" / a.config / f"{a.modelo}_{a.brazo}{'_dryrun' if a.dry_run else ''}"
    cache = cache_mod.CacheDisco(Path(a.cache) if a.cache else RAIZ / "data" / "banco" / ("cache_dryrun" if a.dry_run else "cache"))
    control = crear_control(cfg, salida, dry_run=a.dry_run, tope_usd=a.tope_usd)
    indice = Indice(cargar_corpus(cfg.rag), cfg.rag) if cfg.brazo(a.brazo)["contexto"] else None
    cliente = crear_cliente(cfg, a.modelo, dry_run=a.dry_run)
    try:
        res = correr(cfg, a.modelo, a.brazo, muestra, cliente, cache, control, indice=indice, reintentar_sin_prediccion=a.reintentar_sin_prediccion)
    except TopeExcedido as e:
        print("DETENIDA:", e, "(lo hecho queda en caché; suba el tope y reanude)", file=sys.stderr)
        return 3
    except CorridaInterrumpida as e:
        print("INTERRUMPIDA:", e, file=sys.stderr)
        return 4
    except CuentaSinCredito as e:
        print("DETENIDA SIN CRÉDITO:", e, "(recargue la cuenta y repita el comando: lo hecho queda en caché)", file=sys.stderr)
        return 6
    exportar(res, salida / "predicciones.jsonl")
    m = metricas(res, muestra)
    m["dry_run"] = a.dry_run
    (salida / "metricas.json").write_text(json.dumps(m, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: m[k] for k in ("n", "f1_es_obligacion", "sin_prediccion", "costo_usd_llamadas_nuevas", "latencia_media_s", "dry_run")}, ensure_ascii=False, default=str))
    return 0


CLAVES = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
SISTEMA_MINIMO_TEXTO = "Los prestadores del servicio deberán presentar a la Agencia el informe anual de calidad."    # texto inventado; no es de ningún corpus


def cmd_verificar_acceso(a) -> int:
    """UNA llamada mínima por modelo del estudio con el prompt de sistema real y un texto inventado: registra solo si respondió, el modelo exacto, los tokens y el costo.
    Nunca imprime claves ni mensajes de error de la API (los de 401 pueden traer la clave enmascarada): solo la clase del error y el código HTTP."""
    import os
    from .clientes import cargar_claves
    from .esquema import ESQUEMA_JSON, SalidaInvalida, validar_salida
    from .gasto import costo_llamada
    from .prompts import construir_prompt
    cfg = cargar(a.config)
    cargar_claves()
    modelos = a.modelo or [m for m, p in cfg.parametros["modelos"].items() if p.get("estudio")]
    salida = Path(a.salida) if a.salida else RAIZ / "data" / "banco" / a.config
    control = crear_control(cfg, salida / "verificacion", dry_run=a.dry_run, tope_usd=a.tope_usd)
    sistema, usuario = construir_prompt(cfg, "Z", SISTEMA_MINIMO_TEXTO, [])
    filas = []
    for m in modelos:
        p = cfg.modelo(m)
        fila = {"modelo": m, "id_pedido": p["id"], "respondio": False, "salida_valida": None, "modelo_exacto": None, "tokens_entrada": 0, "tokens_salida": 0, "costo_usd": 0.0,
                "latencia_s": None, "error": None, "fecha": time.strftime("%Y-%m-%dT%H:%M:%S"), "dry_run": a.dry_run}
        var = CLAVES.get(p.get("servicio"))
        if not a.dry_run and var and os.environ.get(var, "") in ("", "tu_clave"):
            fila["error"] = f"sin clave configurada ({var} vacía o con el valor de ejemplo)"
            filas.append(fila)
            continue
        try:
            control.verificar()
            r = crear_cliente(cfg, m, dry_run=a.dry_run).llamar(sistema, usuario, ESQUEMA_JSON)
            costo = costo_llamada(p["precios"], r.tokens_entrada, r.tokens_salida, r.tokens_entrada_en_cache)
            control.registrar(modelo=m, brazo="verificacion", frag_id="acceso", tokens_entrada=r.tokens_entrada, tokens_salida=r.tokens_salida, costo=costo, intento=1, latencia_s=r.latencia_s)
            try:
                validar_salida(r.texto, SISTEMA_MINIMO_TEXTO)
                valida = True
            except SalidaInvalida:
                valida = False
            fila.update(respondio=True, salida_valida=valida and not r.rechazo, modelo_exacto=r.modelo_exacto, tokens_entrada=r.tokens_entrada, tokens_salida=r.tokens_salida,
                        costo_usd=round(costo, 6), latencia_s=round(r.latencia_s, 3), error="rechazo del modelo (política)" if r.rechazo else None)
        except TopeExcedido as e:
            fila["error"] = "TopeExcedido"
            print("DETENIDA:", e, file=sys.stderr)
        except CuentaSinCredito as e:
            fila["error"] = f"cuenta sin saldo: {e}"
        except Exception as e:          # noqa: BLE001 — solo la clase y el código HTTP; el mensaje puede traer datos de la clave
            fila["error"] = type(e).__name__ + (f" (HTTP {e.status_code})" if getattr(e, "status_code", None) else "")
        filas.append(fila)
    if not a.dry_run:
        salida.mkdir(parents=True, exist_ok=True)
        (salida / "verificacion_acceso.json").write_text(json.dumps(filas, ensure_ascii=False, indent=1), encoding="utf-8")
    for f in filas:
        print(f"{f['modelo']}: respondió={f['respondio']} salida_válida={f['salida_valida']} modelo_exacto={f['modelo_exacto']} costo_usd={f['costo_usd']} error={f['error']}")
    print(f"gasto acumulado del banco: {control.total_global:.4f} USD (tope {cfg.parametros['gasto']['tope_total_usd']})" + (" — SIMULADO: tokens falsos, no se gastó nada" if a.dry_run else ""))
    return 0 if all(f["respondio"] for f in filas) else 5


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verificar-acceso", help="una llamada mínima por modelo del estudio (gasto de centavos); exige claves en .env")
    v.add_argument("--config", default="v1")
    v.add_argument("--modelo", action="append", help="solo este modelo (se puede repetir); por defecto los dos del estudio")
    v.add_argument("--tope-usd", type=float, default=0.25, help="tope de esta verificación (por defecto 0,25 USD)")
    v.add_argument("--dry-run", action="store_true")
    v.add_argument("--salida")
    c = sub.add_parser("correr")
    c.add_argument("--config", default="v1")
    c.add_argument("--modelo", required=True)
    c.add_argument("--brazo", required=True, choices=["Z", "F", "R"])
    c.add_argument("--muestra", default="val100", choices=["val100"], help="solo la submuestra de validation; test no está habilitado")
    c.add_argument("--n", type=int, help="primeros N fragmentos (para pruebas)")
    c.add_argument("--dry-run", action="store_true", help="respuestas falsas, sin red ni gasto")
    c.add_argument("--tope-usd", type=float, help="detiene la corrida al alcanzar este gasto (obligatorio en llamadas reales)")
    c.add_argument("--reintentar-sin-prediccion", action="store_true")
    c.add_argument("--cache")
    c.add_argument("--salida")
    sub.add_parser("estimar")
    a = ap.parse_args(argv)
    if a.cmd == "estimar":
        from .estimar import main as est
        return est([])
    if a.cmd == "verificar-acceso":
        return cmd_verificar_acceso(a)
    return cmd_correr(a)


if __name__ == "__main__":
    raise SystemExit(main())
