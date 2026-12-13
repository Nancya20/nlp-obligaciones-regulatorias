"""Arnés: corre el parser y las invariantes sobre la lista aprobada de 20 documentos.

Guarda de datos: solo documentos con split train/val/aux_train, no confidenciales (lee metadatos del inventario, no
texto). Test, gold y piloto no se abren; cualquier otro `split` lanza `DocumentoNoPermitido` antes de leer el texto.
Los resultados van a `experiments/segmentacion/` (ignorado por git).

Uso:
  python -m src.segmentacion_jerarquica.arnes [--salida experiments/segmentacion/actual]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd

from .invariantes import verificar
from .parser import construir_arbol

RAIZ = Path(__file__).resolve().parents[2]
LISTA = Path(__file__).with_name("lista_20_documentos.json")
SPLITS_PERMITIDOS = {"train", "val", "aux_train"}
DOCLING_ENV = Path.home() / "docling_env"        # ruta ASCII fuera del repo (ver ejecutar_docling.py)


class DocumentoNoPermitido(RuntimeError):
    pass


def cargar_lista(ruta: Path = LISTA) -> dict:
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def exigir_permitidos(doc_ids: list[str], inventario: pd.DataFrame) -> pd.DataFrame:
    """Devuelve las filas del inventario de `doc_ids`; lanza si falta alguno o no es de un split permitido."""
    inv = inventario.set_index("doc_id")
    faltan = [d for d in doc_ids if d not in inv.index]
    if faltan:
        raise DocumentoNoPermitido(f"no están en el inventario: {faltan}")
    filas = inv.loc[doc_ids]
    malos = filas[~filas["split"].isin(SPLITS_PERMITIDOS) | filas["confidencial"].fillna(True).astype(bool)]
    if len(malos):
        raise DocumentoNoPermitido("documentos fuera de train/val/aux_train o confidenciales: "
                                   + ", ".join(f"{i} (split={r.split}, confidencial={r.confidencial})" for i, r in malos.iterrows()))
    return filas


def exportar_entrada_docling(doc_ids: list[str], inventario: pd.DataFrame, destino: Path,
                             dir_trabajo: Path | None = None) -> dict:
    """Escribe `entrada.json` (doc_id -> PDF) para el ejecutor de Docling (que corre en otro entorno).

    Aplica la guarda de splits y verifica que cada PDF exista y que su SHA-256 coincida con el del inventario.
    Con `dir_trabajo` (ruta ASCII) copia cada PDF como `<doc_id>.pdf` —nombre seguro, sin acentos ni espacios— y la
    entrada apunta a la copia (se verifica su SHA-256); el original y el inventario no se tocan."""
    filas = exigir_permitidos(doc_ids, inventario)
    entrada = {}
    if dir_trabajo is not None:
        dir_trabajo.mkdir(parents=True, exist_ok=True)
    for d, r in filas.iterrows():
        pdf = Path(r["ruta_absoluta"])
        if not pdf.is_file():
            raise FileNotFoundError(f"{d}: no existe {pdf}")
        sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if sha != r["sha256"]:
            raise ValueError(f"{d}: el SHA-256 del PDF no coincide con el inventario")
        reg = {"pdf": str(pdf), "sha256": sha, "n_paginas": int(r["n_paginas"])}
        if dir_trabajo is not None:
            copia = dir_trabajo / f"{d}.pdf"
            shutil.copyfile(pdf, copia)
            if hashlib.sha256(copia.read_bytes()).hexdigest() != sha:
                raise ValueError(f"{d}: la copia de trabajo no coincide con el original")
            reg.update({"pdf": str(copia), "pdf_origen": str(pdf), "copia_de_trabajo": True})
        entrada[d] = reg
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(entrada, ensure_ascii=False, indent=1), encoding="utf-8")
    return entrada


def limpiar_copias(entrada: dict, dir_trabajo: Path) -> int:
    """Borra SOLO las copias de trabajo que creó `exportar_entrada_docling` (`<doc_id>.pdf` dentro de `dir_trabajo`).

    Nunca borra un original: ignora cualquier entrada sin `copia_de_trabajo` o cuyo archivo no sea `dir_trabajo/<doc_id>.pdf`.
    Quita el directorio si queda vacío. Devuelve cuántas copias borró."""
    borradas = 0
    base = dir_trabajo.resolve()
    for d, reg in entrada.items():
        if not reg.get("copia_de_trabajo"):
            continue
        p = Path(reg["pdf"]).resolve()
        if p.parent == base and p.name == f"{d}.pdf" and p.is_file():
            p.unlink()
            borradas += 1
    if base.is_dir() and not any(base.iterdir()):
        base.rmdir()
    return borradas


def _ejecutar(cmd: list[str], env: dict) -> int:
    return subprocess.run(cmd, env={**os.environ, **env}, cwd=RAIZ).returncode


def correr_docling(doc_ids: list[str], inventario: pd.DataFrame, *, python_docling: Path, dir_trabajo: Path,
                   salida: Path, hf_home: Path, solo: list[str] | None = None, ejecutor=_ejecutar) -> dict:
    """Copia los PDF a `dir_trabajo`, corre el ejecutor de Docling ahí (se detiene al primer error) y borra las copias.

    Las salidas (texto, mapa de páginas, tiempos) quedan en `salida`. Devuelve un resumen con el código de salida y los
    errores registrados. Las copias se borran siempre, incluso si Docling falla o el ejecutor lanza una excepción."""
    ids = solo or doc_ids
    entrada_json = salida / "entrada.json"
    entrada = exportar_entrada_docling(ids, inventario, entrada_json, dir_trabajo)
    try:
        cmd = [str(python_docling), "-X", "utf8", "-m", "src.segmentacion_jerarquica.ejecutar_docling",
               "--entrada", str(entrada_json), "--salida", str(salida), "--calentar", "--detener-al-primer-error"]
        codigo = ejecutor(cmd, {"HF_HOME": str(hf_home)})
    finally:
        borradas = limpiar_copias(entrada, dir_trabajo)
    errores = sorted((salida / "meta").glob("*_ERROR.txt")) if (salida / "meta").is_dir() else []
    return {"codigo": codigo, "copias_borradas": borradas, "errores": [str(e) for e in errores],
            "documentos": len(entrada)}


def analizar(doc_id: str, texto: str, mapa_paginas=None) -> tuple[dict, list[dict]]:
    t0 = time.perf_counter()
    arbol = construir_arbol(texto, doc_id, mapa_paginas)
    seg = time.perf_counter() - t0
    anomalias, resumen = verificar(arbol, texto)
    resumen["segundos_parser"] = round(seg, 4)
    return resumen, [a.a_dict() for a in anomalias]


def correr(doc_ids: list[str], inventario: pd.DataFrame, dir_textos: Path, salida: Path) -> list[dict]:
    exigir_permitidos(doc_ids, inventario)          # ANTES de leer cualquier texto
    salida.mkdir(parents=True, exist_ok=True)
    resumenes, filas = [], []
    for d in doc_ids:
        texto = (dir_textos / f"{d}.txt").read_text(encoding="utf-8")
        r, an = analizar(d, texto)
        resumenes.append(r)
        filas += an
    (salida / "resumen.json").write_text(json.dumps(resumenes, ensure_ascii=False, indent=1), encoding="utf-8")
    (salida / "anomalias.jsonl").write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in filas), encoding="utf-8")
    return resumenes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--salida", type=Path, default=RAIZ / "experiments" / "segmentacion" / "actual")
    ap.add_argument("--lista", type=Path, default=LISTA)
    ap.add_argument("--textos", type=Path, default=RAIZ / "data" / "interim" / "textos",
                    help="carpeta con <doc_id>.txt (p. ej. los textos que produjo Docling)")
    ap.add_argument("--preparar-docling", type=Path, metavar="ENTRADA_JSON",
                    help="solo escribe la entrada (PDF + SHA-256) para el ejecutor de Docling y termina")
    ap.add_argument("--docling", action="store_true",
                    help="copia los PDF a --dir-trabajo, corre Docling ahí, guarda las salidas en --salida-docling y borra las copias")
    ap.add_argument("--python-docling", type=Path, default=DOCLING_ENV / "venv" / "Scripts" / "python.exe")
    ap.add_argument("--dir-trabajo", type=Path, default=DOCLING_ENV.parent / "docling_trabajo",
                    help="ruta ASCII donde se copian los PDF durante la corrida (se borra al terminar)")
    ap.add_argument("--hf-home", type=Path, default=DOCLING_ENV / "hf_cache")
    ap.add_argument("--salida-docling", type=Path, default=RAIZ / "experiments" / "docling" / "salida")
    ap.add_argument("--solo", nargs="*", help="procesar solo estos doc_id (con --docling o en el análisis)")
    a = ap.parse_args()
    ids = [d["doc_id"] for d in cargar_lista(a.lista)["documentos"]]
    inv = pd.read_parquet(RAIZ / "data" / "interim" / "inventario_docs.parquet")
    if a.docling:
        r = correr_docling(ids, inv, python_docling=a.python_docling, dir_trabajo=a.dir_trabajo, salida=a.salida_docling,
                           hf_home=a.hf_home, solo=a.solo)
        print(json.dumps(r, ensure_ascii=False, indent=1))
        for e in r["errores"]:
            print(f"\n--- {e}\n" + "\n".join(Path(e).read_text(encoding="utf-8").splitlines()[-12:]))
        raise SystemExit(r["codigo"] or (1 if r["errores"] else 0))
    if a.preparar_docling:
        ent = exportar_entrada_docling(ids, inv, a.preparar_docling)
        print(f"{len(ent)} PDF verificados (split permitido, SHA-256 coincide) -> {a.preparar_docling}")
        return
    res = correr(a.solo or ids, inv, a.textos, a.salida)
    print(f"{'doc_id':<16}{'art':>5}{'num':>5}{'lit':>5}{'sinnodo':>8}{'anom':>6}")
    for r in res:
        print(f"{r['doc_id']:<16}{r['articulo']:>5}{r['numeral']:>5}{r['literal']:>5}{r['lineas_sin_nodo']:>8}{r['n_anomalias']:>6}")


if __name__ == "__main__":
    main()
