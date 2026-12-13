"""Diagnóstico de NORMALIZACIÓN del texto del subconjunto posterior al corte (2026-11-21; ampliación del criterio registrada a las 10:31 en el plan y la bitácora): solo CIFRAS agregadas.

Motivo: B1, B2 y los dos codificadores predijeron «no» en los 31 fragmentos. Aquí se mide, sobre el texto que recibieron esos brazos (los mismos 31 documentos de los paquetes de los anotadores, con el SHA-256 del manifiesto verificado), qué formas Unicode trae
(NFC y NFD, marcas combinantes), cuánto de mayúsculas, qué caracteres raros hay (control, de formato, espacios no estándar, sustitución, privados, letras no latinas), y cuántos «sí» da B1 con el texto tal cual y con el texto en NFC. Como referencia, las mismas cifras sobre una muestra de fragmentos de ENTRENAMIENTO.
Pasa por `src.guard` con el propósito `diagnostico_postcorte_texto` (solo estadísticas agregadas; una apertura declarada del texto del subconjunto). Por pantalla y en la salida: solo conteos y proporciones; nunca texto ni identificadores de fragmentos.

Uso:  python -m src.evaluacion.diagnostico_normalizacion --manifiesto manifest_post_corte.csv --paquetes post_corte/paquetes --salida SALIDA [--parquet fragmentos.parquet] [--n-train 300]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from .. import guard

PROPOSITO = "diagnostico_postcorte_texto"
CATEGORIAS_RARAS = {"Cc": "control", "Cf": "formato", "Co": "uso_privado", "Cs": "sustituto", "Cn": "no_asignado"}


class DiagnosticoInvalido(RuntimeError):
    pass


def _resumen(xs: list[float], d: int = 3) -> dict:
    return {"min": round(min(xs), d), "mediana": round(statistics.median(xs), d), "max": round(max(xs), d)} if xs else {"min": None, "mediana": None, "max": None}


def _es_raro_espacio(c: str) -> bool:
    return unicodedata.category(c) == "Zs" and c != " "


def estadisticas(textos: list[str]) -> dict:
    """Cifras agregadas de normalización, mayúsculas y caracteres raros de una lista de textos (nunca devuelve texto)."""
    n = len(textos)
    cuenta_raros: Counter = Counter()
    textos_con: Counter = Counter()
    ratios, longitudes = [], []
    nfc_igual = nfd_igual = con_combinantes = total_combinantes = todo_mayus = no_latinas = 0
    for t in textos:
        longitudes.append(len(t))
        nfc_igual += unicodedata.normalize("NFC", t) == t
        nfd_igual += unicodedata.normalize("NFD", t) == t
        comb = sum(1 for c in t if unicodedata.combining(c))
        con_combinantes += comb > 0
        total_combinantes += comb
        letras = [c for c in t if c.isalpha()]
        r = sum(1 for c in letras if c.isupper()) / len(letras) if letras else 0.0
        ratios.append(r)
        todo_mayus += r > 0.9
        encontrados = set()
        for c in t:
            cat = unicodedata.category(c)
            if cat in CATEGORIAS_RARAS and c not in "\n\t":
                cuenta_raros[CATEGORIAS_RARAS[cat]] += 1
                encontrados.add(CATEGORIAS_RARAS[cat])
            if c == "�":
                cuenta_raros["sustitucion_fffd"] += 1
                encontrados.add("sustitucion_fffd")
            if c == " ":
                cuenta_raros["espacio_no_separable"] += 1
                encontrados.add("espacio_no_separable")
            elif _es_raro_espacio(c):
                cuenta_raros["otro_espacio_unicode"] += 1
                encontrados.add("otro_espacio_unicode")
            if c == "\r":
                cuenta_raros["retorno_de_carro"] += 1
                encontrados.add("retorno_de_carro")
            if c.isalpha() and "LATIN" not in unicodedata.name(c, "LATIN"):
                no_latinas += 1
                cuenta_raros["letra_no_latina"] += 1
                encontrados.add("letra_no_latina")
        for k in encontrados:
            textos_con[k] += 1
    return {"n": n, "longitud_caracteres": _resumen([float(x) for x in longitudes], 0), "ya_en_nfc": nfc_igual, "ya_en_nfd": nfd_igual, "con_marcas_combinantes": con_combinantes, "total_marcas_combinantes": total_combinantes,
            "proporcion_de_mayusculas_en_las_letras": _resumen(ratios), "textos_casi_todo_en_mayusculas": todo_mayus, "caracteres_raros": dict(sorted(cuenta_raros.items())), "textos_con_algun_caracter_raro": dict(sorted(textos_con.items()))}


def marcadores_b1(textos: list[str], clasificar=None) -> dict:
    """Cuántos «sí» da B1 con el texto tal cual, en NFC y en NFD (cifras; el clasificador se puede inyectar en las pruebas)."""
    if clasificar is None:
        from ..train.baseline import clasificar_reglas_aprobado as clasificar

    def n_si(ts):
        return sum(1 for t in ts if clasificar(t)["es_obligacion"] == "si")
    return {"n": len(textos), "si_con_el_texto_tal_cual": n_si(textos), "si_con_nfc": n_si([unicodedata.normalize("NFC", t) for t in textos]), "si_con_nfd": n_si([unicodedata.normalize("NFD", t) for t in textos]),
            "textos_que_cambian_al_pasar_a_nfc": sum(1 for t in textos if unicodedata.normalize("NFC", t) != t)}


def leer_textos_postcorte(manifiesto: Path, paquetes: Path) -> list[str]:
    """Texto del subconjunto (paquetes de los anotadores), con el SHA-256 del manifiesto verificado; por el guardián (propósito `diagnostico_postcorte_texto`)."""
    guard.autorizar_test("estadísticas agregadas de normalización del texto del subconjunto posterior al corte (solo cifras; sin reproducir texto)", PROPOSITO)
    with open(manifiesto, encoding="utf-8-sig", newline="") as fh:
        filas = list(csv.DictReader(fh))
    disponibles = {}
    for d in sorted(Path(paquetes).glob("paquete_postcorte_*/documentos")):
        for f in d.glob("frag_*.txt"):
            disponibles.setdefault(f.name, f)
    textos = []
    for r in filas:
        ruta = disponibles.get(r["nombre_opaco"])
        if ruta is None:
            raise DiagnosticoInvalido("falta un documento del lote en los paquetes")
        b = ruta.read_bytes()
        if hashlib.sha256(b).hexdigest() != r["sha256"]:
            raise DiagnosticoInvalido("un documento del lote no coincide con el SHA-256 del manifiesto")
        textos.append(b.decode("utf-8"))
    return textos


def muestra_entrenamiento(parquet: Path, n: int = 300, semilla: int = 42) -> list[str]:
    """Referencia: texto de fragmentos candidatos de ENTRENAMIENTO (solo el split train; nunca validación ni prueba)."""
    import pandas as pd
    f = pd.read_parquet(parquet, columns=["texto", "split", "candidato"], filters=[("split", "==", "train")])
    assert set(f.split.unique()) <= {"train"}
    f = f[f.candidato.astype(bool) & f.texto.notna()]
    return f.sample(n=min(n, len(f)), random_state=semilla).texto.tolist()


def diagnosticar(textos_pc: list[str], textos_train: list[str], clasificar=None) -> dict:
    return {"post_corte": {"estadisticas": estadisticas(textos_pc), "b1": marcadores_b1(textos_pc, clasificar)},
            "referencia_entrenamiento": {"estadisticas": estadisticas(textos_train), "b1": marcadores_b1(textos_train, clasificar)},
            "nota": "solo cifras agregadas; el texto no se imprime ni se guarda; apertura declarada del texto del subconjunto por el propósito diagnostico_postcorte_texto"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifiesto", type=Path, required=True)
    ap.add_argument("--paquetes", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--parquet", type=Path, default=None)
    ap.add_argument("--n-train", type=int, default=300)
    a = ap.parse_args(argv)
    from .evaluacion_final import PARQUET
    try:
        pc = leer_textos_postcorte(a.manifiesto, a.paquetes)
        tr = muestra_entrenamiento(a.parquet or PARQUET, a.n_train)
        res = diagnosticar(pc, tr)
    except DiagnosticoInvalido as e:
        print("NO CALCULADO:", e, file=sys.stderr)
        return 2
    a.salida.mkdir(parents=True, exist_ok=True)
    ruta = a.salida / "diagnostico_normalizacion_postcorte.json"
    ruta.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
