"""Proveedores de modelos con una interfaz común: `llamar(sistema, usuario, esquema) -> Respuesta`.

  · "directo" (el del estudio): API del fabricante, `ClienteOpenAI` (GPT-5.5) y `ClienteAnthropic` (Claude Opus 5). Sin gateway intermedio y SIN respaldo
    automático en otro proveedor o modelo.
  · "local" (demo sin red): `ClienteLocal`, un servidor Ollama en esta misma máquina (solo acepta localhost). No es un brazo del estudio.
  · `ClienteSimulado` (`--dry-run`, el único que usan las pruebas): respuestas falsas, sin red ni gasto.
Solo se usan las API directas de los fabricantes, que permiten fijar el modelo y la versión (requisito de reproducibilidad).

Todos devuelven una `Respuesta` con el texto JSON, los tokens, el modelo EXACTO que devolvió la API y la latencia. Los clientes directos importan su SDK
al construirse (no al importar este módulo) y leen la clave SOLO de la variable de entorno (`.env` cargado por `cargar_claves`); la clave no se guarda, no se
imprime y no sale en ningún registro. Un rechazo por política (`refusal`) se devuelve como `rechazo=True` y la corrida lo cuenta como SIN_PREDICCION.

Los clientes reales NO se han probado contra la API hasta que `python -m src.banco.cli verificar-acceso` lo haga (una llamada mínima por modelo): lo único
verificado antes es el flujo con el cliente simulado y el local con un servidor falso.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


class ErrorTransitorio(RuntimeError):
    """Red caída, 429 o 5xx: se espera y se reintenta; si no se resuelve, la corrida se interrumpe y se puede reanudar."""


class CuentaSinCredito(RuntimeError):
    """La cuenta del proveedor no tiene saldo: reintentar no sirve; la corrida se detiene con un mensaje claro (lo hecho queda en caché)."""


def _sin_credito(e) -> bool:
    cuerpo = getattr(e, "body", None)
    cuerpo = cuerpo.get("error", cuerpo) if isinstance(cuerpo, dict) else {}
    return (getattr(e, "code", None) in ("insufficient_quota", "credit_balance_exhausted") or (cuerpo or {}).get("code") in ("insufficient_quota", "credit_balance_exhausted")
            or "credit balance is too low" in str(getattr(e, "message", "")).lower())


@dataclass
class Respuesta:
    texto: str
    tokens_entrada: int
    tokens_salida: int
    modelo_exacto: str
    latencia_s: float
    tokens_entrada_en_cache: int = 0
    rechazo: bool = False


def cargar_claves(ruta: Path | None = None) -> None:
    """Carga `.env` (ignorado por Git) en el entorno. No devuelve ni imprime ninguna clave."""
    from dotenv import load_dotenv
    load_dotenv(ruta or RAIZ / ".env", override=False)


def _clave(nombre: str) -> str:
    v = os.environ.get(nombre, "")
    if not v or v == "tu_clave":
        raise RuntimeError(f"falta {nombre}: póngala en .env (el archivo está en .gitignore); nunca en el código")
    return v


class ClienteSimulado:
    """Respuestas falsas y deterministas (una función del prompt); no hace ninguna llamada de red ni gasta nada."""

    def __init__(self, modelo: str = "simulado", *, fallar_primer_intento_cada: int = 0, rechazar_cada: int = 0, interrumpir_tras: int | None = None):
        self.modelo, self.llamadas = modelo, 0
        self.fallar_primer_intento_cada, self.rechazar_cada, self.interrumpir_tras = fallar_primer_intento_cada, rechazar_cada, interrumpir_tras
        self._vistos: dict[str, int] = {}

    def llamar(self, sistema: str, usuario: str, esquema: dict) -> Respuesta:
        if self.interrumpir_tras is not None and self.llamadas >= self.interrumpir_tras:
            raise ErrorTransitorio("red caída (simulada)")
        self.llamadas += 1
        h = int(hashlib.sha256(usuario.encode("utf-8")).hexdigest(), 16)
        n_prev = self._vistos.get(usuario, 0)
        self._vistos[usuario] = n_prev + 1
        fragmento = usuario.split("<fragmento>")[-1].split("</fragmento>")[0].strip()
        base = Respuesta(texto="", tokens_entrada=len(sistema + usuario) // 3, tokens_salida=120, modelo_exacto=f"{self.modelo}-sim-0001", latencia_s=0.0)
        if self.rechazar_cada and h % self.rechazar_cada == 0:
            base.rechazo = True
            return base
        if self.fallar_primer_intento_cada and h % self.fallar_primer_intento_cada == 0 and n_prev == 0:
            base.texto = '{"es_obligacion": "quizá"}'
            return base
        es = "si" if h % 3 else "no"
        tipo = ("mandato", "prohibicion", "habilitacion")[h % 3]
        dest = (None, "operador", "regulador", "usuario_final")[h % 4]
        d = {"es_obligacion": es, "subtipo_no_obligacion": ("constitutiva" if h % 2 else None) if es == "no" else None,
             "pares": [{"tipo": tipo, "destinatario": dest}] if es == "si" else [], "evidencia": fragmento[:40] if es == "si" else ""}
        base.texto = json.dumps(d, ensure_ascii=False)
        return base


class ClienteOpenAI:
    def __init__(self, params: dict):
        from openai import OpenAI
        self.params = params
        self.cliente = OpenAI(api_key=_clave("OPENAI_API_KEY"), max_retries=0)      # los reintentos de red los gestiona la corrida (y quedan registrados)

    def llamar(self, sistema: str, usuario: str, esquema: dict) -> Respuesta:
        import openai
        p = self.params
        t0 = time.time()
        try:
            r = self.cliente.responses.create(
                model=p["id"], instructions=sistema, input=usuario, max_output_tokens=p["max_tokens_salida"], reasoning=p["razonamiento"],
                text={"format": {"type": "json_schema", "name": "esquema_aprobado_v1", "schema": _estricto(esquema), "strict": True}})
        except (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError, openai.APITimeoutError) as e:
            if _sin_credito(e):
                raise CuentaSinCredito("OpenAI: la cuenta no tiene saldo (insufficient_quota)") from None
            raise ErrorTransitorio(type(e).__name__) from e
        u = r.usage
        rechazo = any(getattr(c, "type", "") == "refusal" for it in (r.output or []) for c in (getattr(it, "content", None) or []))
        return Respuesta(texto=r.output_text or "", tokens_entrada=u.input_tokens, tokens_salida=u.output_tokens, modelo_exacto=r.model, latencia_s=time.time() - t0,
                         tokens_entrada_en_cache=getattr(getattr(u, "input_tokens_details", None), "cached_tokens", 0) or 0, rechazo=rechazo)


class ClienteAnthropic:
    def __init__(self, params: dict):
        import anthropic
        self.params = params
        self.cliente = anthropic.Anthropic(api_key=_clave("ANTHROPIC_API_KEY"), max_retries=0)

    def llamar(self, sistema: str, usuario: str, esquema: dict) -> Respuesta:
        import anthropic
        p = self.params
        t0 = time.time()
        try:
            # output_config va por extra_body para no depender de la versión instalada del SDK; sin temperature/top_p (la API los rechaza con valores no predeterminados)
            extra = {"output_config": {"effort": p["esfuerzo"], "format": {"type": "json_schema", "schema": _estricto(esquema)}}}
            if p.get("pensamiento") == "disabled":
                extra["thinking"] = {"type": "disabled"}                    # Opus 5 lo admite con esfuerzo low/medium/high
            r = self.cliente.messages.create(
                model=p["id"], max_tokens=p["max_tokens_salida"], system=sistema, messages=[{"role": "user", "content": usuario}], extra_body=extra)
        except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APITimeoutError, anthropic.BadRequestError) as e:
            if _sin_credito(e):
                raise CuentaSinCredito("Anthropic: la cuenta no tiene saldo (credit balance too low)") from None
            if isinstance(e, anthropic.BadRequestError):
                raise
            raise ErrorTransitorio(type(e).__name__) from e
        texto = next((b.text for b in r.content if b.type == "text"), "")
        u = r.usage
        return Respuesta(texto=texto, tokens_entrada=u.input_tokens + (u.cache_read_input_tokens or 0), tokens_salida=u.output_tokens, modelo_exacto=r.model,
                         latencia_s=time.time() - t0, tokens_entrada_en_cache=u.cache_read_input_tokens or 0, rechazo=(r.stop_reason == "refusal"))


class ClienteLocal:
    """Modelo local vía Ollama (`POST /api/chat`) para la demo sin red. Solo acepta direcciones de esta máquina; admite temperatura 0 y semilla fija.

    `transporte(url, cuerpo) -> dict` se puede inyectar (las pruebas usan uno falso); el real usa `urllib` y nunca sale de localhost."""

    def __init__(self, params: dict, transporte=None):
        from urllib.parse import urlparse
        self.params = params
        host = urlparse(params["url"]).hostname
        if host not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError(f"el proveedor local solo acepta localhost, no {host!r}")
        self._transporte = transporte or self._http

    @staticmethod
    def _http(url: str, cuerpo: dict) -> dict:
        import urllib.error
        import urllib.request
        req = urllib.request.Request(url, data=json.dumps(cuerpo).encode("utf-8"), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise ErrorTransitorio(type(e).__name__) from e

    def llamar(self, sistema: str, usuario: str, esquema: dict) -> Respuesta:
        p = self.params
        t0 = time.time()
        d = self._transporte(p["url"].rstrip("/") + "/api/chat", {
            "model": p["id"], "stream": False, "format": _estricto(esquema),
            "messages": [{"role": "system", "content": sistema}, {"role": "user", "content": usuario}],
            "options": {"temperature": p["temperatura"], "seed": p["semilla"], "num_predict": p["max_tokens_salida"]}})
        return Respuesta(texto=(d.get("message") or {}).get("content", ""), tokens_entrada=int(d.get("prompt_eval_count", 0)), tokens_salida=int(d.get("eval_count", 0)),
                         modelo_exacto=d.get("model", p["id"]), latencia_s=time.time() - t0)


def _estricto(esquema: dict) -> dict:
    return json.loads(json.dumps(esquema))


def crear_cliente(cfg, modelo: str, *, dry_run: bool = False, **simulado):
    """Proveedor de un modelo de la configuración. `dry_run` devuelve siempre el simulado (sin red, sin claves). No hay respaldo entre proveedores."""
    if dry_run:
        return ClienteSimulado(modelo, **simulado)
    p = cfg.modelo(modelo)
    if p["proveedor"] == "local":
        return ClienteLocal(p)
    if p["proveedor"] != "directo":
        raise ValueError(f"proveedor desconocido: {p['proveedor']} (solo «directo» y «local»)")
    cargar_claves()
    if p["servicio"] == "openai":
        return ClienteOpenAI(p)
    if p["servicio"] == "anthropic":
        return ClienteAnthropic(p)
    raise ValueError(f"servicio desconocido: {p['servicio']}")
