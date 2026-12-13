"""Cronómetro de línea de comandos para el estudio de tiempos (OE5).

  python -m src.oe5.cronometro iniciar P1 V3 asistido
  python -m src.oe5.cronometro pausar --motivo llamada
  python -m src.oe5.cronometro reanudar
  python -m src.oe5.cronometro terminar --obligaciones 14
  python -m src.oe5.cronometro consolidar            # escribe registro_tiempos.csv (minutos netos, sin pausas)

Los eventos van a `data/oe5/eventos_tiempos.jsonl` (fuera de Git) y solo llevan el código del analista y de la norma.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .tiempos import Cronometro, consolidar

RAIZ = Path(__file__).resolve().parents[2]
EVENTOS = RAIZ / "data" / "oe5" / "eventos_tiempos.jsonl"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eventos", default=str(EVENTOS))
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("iniciar")
    i.add_argument("analista")
    i.add_argument("norma")
    i.add_argument("condicion", choices=["manual", "asistido"])
    p = sub.add_parser("pausar")
    p.add_argument("--motivo", default="")
    sub.add_parser("reanudar")
    t = sub.add_parser("terminar")
    t.add_argument("--obligaciones", type=int)
    sub.add_parser("consolidar")
    a = ap.parse_args(argv)
    c = Cronometro(Path(a.eventos))
    if a.cmd == "iniciar":
        c.iniciar(a.analista, a.norma, a.condicion)
    elif a.cmd == "pausar":
        c.pausar(a.motivo)
    elif a.cmd == "reanudar":
        c.reanudar()
    elif a.cmd == "terminar":
        c.terminar(a.obligaciones)
    else:
        df = consolidar(Path(a.eventos))
        salida = Path(a.eventos).with_name("registro_tiempos.csv")
        df.to_csv(salida, index=False)
        print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
