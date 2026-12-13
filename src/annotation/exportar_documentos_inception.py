"""Convierte los fragmentos de un lote de muestreo (`data/sampling/test_telecom_<version>/lote_anotador_A.csv`)
en archivos de texto plano, uno por `frag_id`, listos para importar en INCEpTION como documentos.

Un documento de INCEpTION = un fragmento (`docs/decisiones/herramienta_anotacion.md`): así el offset que INCEpTION
asigna (empieza en 0 por documento) sirve directo para `src/agreement/acuerdo.py`, sin recalcular contra
`char_start`/`char_end` del documento original.

`lote_anotador_A.csv` y `lote_anotador_B.csv` tienen el MISMO contenido en distinto orden (`exportar_lotes()` en
`src/sampling/muestreo_test.py`) — ese orden era para el flujo manual en CSV. En INCEpTION el conjunto de
documentos es único y compartido por el proyecto (ambos anotadores anotan los mismos documentos, cada uno con su
propia cuenta), así que este script parte de A y descarta el orden.

Salida (bajo `data/sampling/test_telecom_<version>/inception_<piloto|completo>/`):
  documentos/<nombre_documento>.txt   — un archivo por fragmento, solo el texto (sin cabecera ni metadatos)
  manifest_documentos.csv             — frag_id, nombre_documento, archivo, pagina, seccion, char_start, char_end
                                         (el parser de exportación de INCEpTION, aún no implementado, debe unir
                                         por nombre_documento — nunca derivar frag_id parseando el nombre)

Uso:
  python -m src.annotation.exportar_documentos_inception --version v3_t2_rng_estable --n 60
  python -m src.annotation.exportar_documentos_inception --version v3_t2_rng_estable --todos   # ronda definitiva
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import cargar
from ..guard import autorizar_test

COLUMNAS_MANIFEST = ["frag_id", "nombre_documento", "archivo", "pagina", "seccion", "char_start", "char_end"]


def nombre_documento(frag_id: str) -> str:
    """`frag_id` (p. ej. 'tel-09e06d0c7e:00529') -> nombre de archivo válido en Windows/INCEpTION
    ('tel-09e06d0c7e_00529.txt'). Reversible solo vía `manifest_documentos.csv` — no parsear el nombre para
    recuperar el frag_id, siempre buscarlo en el manifest."""
    return frag_id.replace(":", "_") + ".txt"


def seleccionar_piloto(lote: pd.DataFrame, n: int, semilla: int) -> pd.DataFrame:
    """Subconjunto determinístico de n fragmentos, independiente del orden de entrada (para que ambos anotadores
    reciban exactamente los mismos documentos): ordena por frag_id y permuta con la semilla del proyecto."""
    base = lote.sort_values("frag_id").reset_index(drop=True)
    if n >= len(base):
        return base
    elegidos = sorted(np.random.default_rng(semilla).permutation(len(base))[:n])
    return base.iloc[elegidos].reset_index(drop=True)


def exportar(lote: pd.DataFrame, destino: Path) -> pd.DataFrame:
    """Escribe un .txt por fragmento en destino/documentos/ y devuelve el manifest (no lo escribe: lo hace main())."""
    docs = destino / "documentos"
    docs.mkdir(parents=True, exist_ok=True)
    filas = []
    for r in lote.itertuples(index=False):
        nombre = nombre_documento(r.frag_id)
        (docs / nombre).write_text(str(r.texto), encoding="utf-8")
        filas.append({"frag_id": r.frag_id, "nombre_documento": nombre, "archivo": r.archivo, "pagina": r.pagina,
                      "seccion": r.seccion, "char_start": r.char_start, "char_end": r.char_end})
    return pd.DataFrame(filas, columns=COLUMNAS_MANIFEST)


def main() -> None:
    ap = argparse.ArgumentParser(description="Exporta fragmentos de un lote de muestreo a documentos de texto para importar en INCEpTION")
    ap.add_argument("--version", default="v3_t2_rng_estable", help="carpeta data/sampling/test_telecom_<version>/")
    ap.add_argument("--n", type=int, default=60, help="tamaño del piloto (50-100 recomendado, GROUND_TRUTH_GUIDE.md §4); ignorado con --todos")
    ap.add_argument("--todos", action="store_true", help="exporta el gold completo (ronda definitiva), no el piloto")
    args = ap.parse_args()

    cfg = cargar()
    raiz: Path = cfg["_raiz"]
    origen = raiz / "data" / "sampling" / f"test_telecom_{args.version}"
    lote_csv = origen / "lote_anotador_A.csv"
    if not lote_csv.exists():
        raise SystemExit(f"no existe {lote_csv} -- corre antes: python -m src.sampling.muestreo_test --version {args.version}")

    autorizar_test(f"sampling/test_telecom_{args.version}/lote_anotador_A.csv", "fase2_muestreo")
    lote = pd.read_csv(lote_csv, encoding="utf-8-sig")

    seleccion = lote if args.todos else seleccionar_piloto(lote, args.n, int(cfg["semilla"]))
    subconjunto = "completo" if args.todos else "piloto"

    destino = origen / f"inception_{subconjunto}"
    manifest = exportar(seleccion, destino)
    manifest.to_csv(destino / "manifest_documentos.csv", index=False, encoding="utf-8-sig")

    print(f"{len(manifest)} documentos exportados a {destino / 'documentos'}")
    print(f"manifest: {destino / 'manifest_documentos.csv'}")
    print("En INCEpTION: proyecto piloto_telecom_tesis_nlp -> Documents -> Import -> "
          "Format 'Plain text' -> selecciona todos los .txt de la carpeta 'documentos'.")


if __name__ == "__main__":
    main()
