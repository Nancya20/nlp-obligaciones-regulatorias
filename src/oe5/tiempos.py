"""Estudio de tiempos del OE5: asignación contrabalanceada, cronómetro con pausas y análisis pareado.

Diseño: normas de validation emparejadas por tamaño (cada par: una norma `manual`, otra `asistido`); cada analista hace todos los pares, nunca la misma norma dos
veces, con el orden de los pares y de las condiciones contrabalanceado. Resultado principal: minutos por 1 000 palabras hasta la revisión terminada (incluye revisar y
corregir la salida del asistente). Aquí no se llama a ningún modelo ni se abre test.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def asignar(pares: list[tuple[str, str]], analistas: list[str], semilla: int = 42) -> pd.DataFrame:
    """Una fila por (analista, tarea) en el orden en que se hace. Se busca, desde `semilla`, una asignación que cumpla: cada norma se hace en las dos condiciones por
    analistas distintos, y la condición manual va primero en 40–60 % de los pares. Devuelve además la semilla usada en la columna `semilla_usada`."""
    for s in range(semilla, semilla + 5000):
        rng = np.random.default_rng(s)
        filas = []
        for a in analistas:
            for k in rng.permutation(len(pares)):
                x, y = pares[k]
                manual, asist = (x, y) if rng.integers(2) else (y, x)
                primero_manual = bool(rng.integers(2))
                orden = [(manual, "manual"), (asist, "asistido")] if primero_manual else [(asist, "asistido"), (manual, "manual")]
                filas.append([{"analista": a, "par": int(k) + 1, "norma": nm, "condicion": c, "manual_primero_en_par": primero_manual} for nm, c in orden])
        planas = [f for par in filas for f in par]
        df = pd.DataFrame(planas)
        df["orden"] = df.groupby("analista").cumcount() + 1
        cond_por_norma = df.groupby("norma").condicion.nunique()
        if (cond_por_norma == 2).all() and 0.4 <= df.drop_duplicates(["analista", "par"]).manual_primero_en_par.mean() <= 0.6:
            df["semilla_usada"] = s
            return df
    raise RuntimeError("no se encontró una asignación balanceada")


class Cronometro:
    """Registro de eventos (JSONL, solo anexar) con pausas: `consolidar` descuenta las pausas. `reloj` se puede inyectar (pruebas)."""

    def __init__(self, ruta: Path, reloj=time.time):
        self.ruta, self.reloj = Path(ruta), reloj

    def _anotar(self, evento: str, **datos):
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        with self.ruta.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": self.reloj(), "evento": evento, **datos}, ensure_ascii=False) + "\n")

    def iniciar(self, analista: str, norma: str, condicion: str):
        if condicion not in ("manual", "asistido"):
            raise ValueError("condicion: manual o asistido")
        self._anotar("inicio", analista=analista, norma=norma, condicion=condicion)

    def pausar(self, motivo: str = ""):
        self._anotar("pausa", motivo=motivo)

    def reanudar(self):
        self._anotar("reanuda")

    def terminar(self, obligaciones_listadas: int | None = None):
        self._anotar("fin", obligaciones_listadas=obligaciones_listadas)


def consolidar(ruta: Path) -> pd.DataFrame:
    """Una fila por tarea terminada: minutos netos (sin pausas), minutos de pausa y número de pausas. Una tarea sin `fin` no se cuenta (queda como incompleta)."""
    ev = [json.loads(l) for l in Path(ruta).read_text(encoding="utf-8").splitlines() if l.strip()]
    filas, cur = [], None
    for e in ev:
        if e["evento"] == "inicio":
            cur = {"analista": e["analista"], "norma": e["norma"], "condicion": e["condicion"], "t0": e["t"], "pausa_s": 0.0, "n_pausas": 0, "_p": None}
        elif cur is None:
            continue
        elif e["evento"] == "pausa" and cur["_p"] is None:
            cur["_p"], cur["n_pausas"] = e["t"], cur["n_pausas"] + 1
        elif e["evento"] == "reanuda" and cur["_p"] is not None:
            cur["pausa_s"] += e["t"] - cur["_p"]
            cur["_p"] = None
        elif e["evento"] == "fin":
            if cur["_p"] is not None:
                cur["pausa_s"] += e["t"] - cur["_p"]
            filas.append({"analista": cur["analista"], "norma": cur["norma"], "condicion": cur["condicion"], "minutos": (e["t"] - cur["t0"] - cur["pausa_s"]) / 60,
                          "minutos_pausa": cur["pausa_s"] / 60, "n_pausas": cur["n_pausas"], "obligaciones_listadas": e.get("obligaciones_listadas")})
            cur = None
    return pd.DataFrame(filas)


def analizar(registro: pd.DataFrame, palabras: dict[str, int], pares: list[tuple[str, str]], *, n_boot: int = 5000, semilla: int = 42) -> dict:
    """`registro`: filas analista, norma, condicion, minutos. Resultado principal: minutos por 1 000 palabras; diferencia manual − asistido y reducción relativa
    (manual − asistido)/manual por (analista, par), con IC percentil por bootstrap de esas diferencias y Wilcoxon exacto. Con pocos analistas es EXPLORATORIO."""
    from scipy.stats import wilcoxon
    r = registro.copy()
    r["min_por_mil"] = r.minutos / r.norma.map(palabras) * 1000
    par_de = {n: i + 1 for i, p in enumerate(pares) for n in p}
    r["par"] = r.norma.map(par_de)
    ancho = r.pivot_table(index=["analista", "par"], columns="condicion", values="min_por_mil", aggfunc="mean").dropna()
    d = (ancho["manual"] - ancho["asistido"]).to_numpy()
    red = ((ancho["manual"] - ancho["asistido"]) / ancho["manual"]).to_numpy()
    rng = np.random.default_rng(semilla)
    boot = [rng.choice(red, len(red)).mean() for _ in range(n_boot)] if len(red) else []
    p = float(wilcoxon(d, method="exact").pvalue) if len(d) >= 5 and np.any(d != 0) else float("nan")
    return {"n_diferencias": len(d), "n_analistas": int(registro.analista.nunique()), "mediana_diferencia_min_por_mil_palabras": float(np.median(d)) if len(d) else float("nan"),
            "reduccion_relativa_media": float(red.mean()) if len(red) else float("nan"),
            "ic95_reduccion_relativa_bootstrap": (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))) if boot else None,
            "wilcoxon_exacto_p": p, "por_analista": {a: float(np.mean([x for (an, _), x in zip(ancho.index, red) if an == a])) for a in sorted({i[0] for i in ancho.index})},
            "advertencia": "exploratorio: pocos analistas; no generaliza a otros analistas ni a otras normas"}
