"""Redondeo único de todas las cifras generadas desde los JSON: half-up (los empates se redondean hacia arriba en valor absoluto), no el redondeo del formato de Python (que parte del binario y da 71,2 para 71,25).
Se quita antes el ruido de coma flotante (12 decimales), de modo que 100 * 0,7125 = 71,25 se redondea a 71,3 y 0,7125 a 0,713: la misma cifra sale igual en proporción y en porcentaje."""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal


def hu(x, d: int = 3) -> str:
    """`x` redondeado a `d` decimales, half-up, como texto con punto decimal (sin separador de miles)."""
    q = Decimal(1).scaleb(-d)
    return str(Decimal(repr(round(float(x), 12))).quantize(q, rounding=ROUND_HALF_UP))
