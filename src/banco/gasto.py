"""Control de gasto: costo estimado antes de correr, costo real por llamada registrado y un tope configurable que detiene la corrida.

Los precios salen de `parametros.yaml` (USD por millón de tokens). `costo_llamada` aplica entrada, entrada en caché y salida; los tokens de razonamiento ya vienen
dentro de los de salida en ambas APIs. El registro de gasto es un JSONL de solo anexar (`gasto.jsonl`); nunca guarda el prompt, la respuesta ni claves.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path


class TopeExcedido(RuntimeError):
    pass


def costo_llamada(precios: dict, tokens_entrada: int, tokens_salida: int, tokens_entrada_en_cache: int = 0) -> float:
    nuevos = max(0, tokens_entrada - tokens_entrada_en_cache)
    return (nuevos * precios["entrada"] + tokens_entrada_en_cache * precios.get("entrada_en_cache", precios["entrada"]) + tokens_salida * precios["salida"]) / 1_000_000


def gasto_acumulado(registro_global: Path) -> float:
    """Suma de `costo_usd` del registro global (0 si no existe). Una línea ilegible DETIENE todo (error): saltarla subestimaría el gasto frente al tope."""
    if not registro_global.is_file():
        return 0.0
    total = 0.0
    for n, linea in enumerate(registro_global.read_text(encoding="utf-8").splitlines(), 1):
        if not linea.strip():
            continue
        try:
            total += float(json.loads(linea)["costo_usd"])
        except (ValueError, TypeError, KeyError) as e:
            raise ValueError(f"registro global de gasto ilegible en la línea {n}; revíselo antes de seguir (el tope depende de él)") from e
    return total


@dataclass
class ControlGasto:
    """`tope_usd`: tope de ESTA corrida (opcional). `tope_total_usd` + `registro_global`: tope de TODO el banco, acumulado entre corridas (el registro global es un
    JSONL de solo anexar); al cruzar `aviso_usd` se avisa UNA vez (`avisar`, por defecto a stderr) y al llegar a `tope_total_usd` la corrida se detiene."""
    tope_usd: float | None = None
    registro: Path | None = None
    gastado: float = 0.0
    llamadas: int = 0
    por_modelo: dict = field(default_factory=dict)
    tope_total_usd: float | None = None
    aviso_usd: float | None = None
    registro_global: Path | None = None
    avisar: object = None
    previo_global: float = 0.0
    _avisado: bool = False

    def __post_init__(self):
        if self.registro_global is not None:
            self.previo_global = gasto_acumulado(Path(self.registro_global))
        self._avisado = self.aviso_usd is not None and self.previo_global >= self.aviso_usd      # ya avisado en una corrida anterior

    @property
    def total_global(self) -> float:
        return self.previo_global + self.gastado

    def verificar(self) -> None:
        """Se llama ANTES de cada llamada: si ya se alcanzó el tope (de la corrida o del banco), detiene la corrida."""
        if self.tope_usd is not None and self.gastado >= self.tope_usd:
            raise TopeExcedido(f"se alcanzó el tope de gasto: {self.gastado:.4f} USD de {self.tope_usd:.4f} USD tras {self.llamadas} llamadas")
        if self.tope_total_usd is not None and self.total_global >= self.tope_total_usd:
            raise TopeExcedido(f"se alcanzó el tope TOTAL del banco: {self.total_global:.4f} USD de {self.tope_total_usd:.4f} USD (acumulado de todas las corridas)")

    def registrar(self, *, modelo: str, brazo: str, frag_id: str, tokens_entrada: int, tokens_salida: int, costo: float, intento: int, latencia_s: float) -> None:
        self.gastado += costo
        self.llamadas += 1
        self.por_modelo[modelo] = self.por_modelo.get(modelo, 0.0) + costo
        if self.registro_global is not None:
            self.registro_global = Path(self.registro_global)
            self.registro_global.parent.mkdir(parents=True, exist_ok=True)
            with self.registro_global.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "modelo": modelo, "brazo": brazo, "frag_id": frag_id, "costo_usd": round(costo, 6)}) + "\n")
        if self.aviso_usd is not None and not self._avisado and self.total_global >= self.aviso_usd:
            self._avisado = True
            msg = f"AVISO DE GASTO: el banco lleva {self.total_global:.2f} USD (aviso a {self.aviso_usd:.2f}; tope {self.tope_total_usd} USD)"
            if self.avisar is not None:
                self.avisar(msg)
            else:
                import sys
                print(msg, file=sys.stderr)
        if self.registro is not None:
            self.registro.parent.mkdir(parents=True, exist_ok=True)
            with self.registro.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "modelo": modelo, "brazo": brazo, "frag_id": frag_id, "intento": intento,
                                    "tokens_entrada": tokens_entrada, "tokens_salida": tokens_salida, "costo_usd": round(costo, 6), "latencia_s": round(latencia_s, 3),
                                    "acumulado_usd": round(self.gastado, 6)}) + "\n")


def estimar(precios: dict, n: int, tokens_entrada: float, tokens_salida: float, *, factor_reintentos: float = 1.0) -> dict:
    """Costo estimado de `n` llamadas con esos tokens medios (sin caché de prompt: es el caso conservador)."""
    c = costo_llamada(precios, int(tokens_entrada), int(tokens_salida)) * n * factor_reintentos
    return {"n": n, "tokens_entrada_medios": round(tokens_entrada), "tokens_salida_medios": round(tokens_salida), "usd": round(c, 2)}
