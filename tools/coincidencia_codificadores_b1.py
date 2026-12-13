"""Coincidencia de cada codificador con la heuristica B1, SOLO entre predicciones guardadas (no lee el gold ni etiquetas; no repite ningun experimento).

Cuenta, sobre los fragmentos de la prueba, en cuantos difiere de B1 la decision de extraccion (es_obligacion) y en cuantos el conjunto de tipos (solo donde ambos predicen «si»). Un fragmento sin prediccion cuenta como «no».
Uso: python tools/coincidencia_codificadores_b1.py CARPETA_DE_PREDICCIONES SALIDA.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CODIFICADORES = ("E-beto", "E-robertalex")


def _leer(ruta: Path) -> dict:
    out = {}
    for ln in ruta.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["frag_id"]] = r.get("prediccion") or {}
    return out


def _es(p: dict) -> str:
    return "si" if p.get("es_obligacion") == "si" else "no"


def _tipos(p: dict) -> frozenset:
    return frozenset(x["tipo"] for x in (p.get("pares") or []) if x.get("tipo"))


def comparar(b1: dict, enc: dict) -> dict:
    ids = sorted(set(b1) | set(enc))
    dif_ext = sum(_es(b1.get(i, {})) != _es(enc.get(i, {})) for i in ids)
    ambos_si = [i for i in ids if _es(b1.get(i, {})) == _es(enc.get(i, {})) == "si"]
    dif_tipo = sum(_tipos(b1[i]) != _tipos(enc[i]) for i in ambos_si)
    return {"n": len(ids), "difieren_en_extraccion": dif_ext, "ambos_predicen_si": len(ambos_si), "difieren_en_el_conjunto_de_tipos": dif_tipo}


def main(argv=None) -> int:
    carpeta, salida = Path(sys.argv[1] if argv is None else argv[0]), Path(sys.argv[2] if argv is None else argv[1])
    b1 = _leer(carpeta / "B1.jsonl")
    res = {e: comparar(b1, _leer(carpeta / f"{e}.jsonl")) for e in CODIFICADORES}
    res["nota"] = "solo predicciones guardadas; sin gold; un fragmento sin prediccion cuenta como «no»"
    salida.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
