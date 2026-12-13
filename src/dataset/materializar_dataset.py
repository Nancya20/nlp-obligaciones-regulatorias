"""Fase 6 (andamiaje, arrancado en paralelo a Fase 5): resume y exporta los splits del dataset experimental.

Fase 5 (ground truth) sigue en curso el 2026-09-26 (piloto anotándose en INCEpTION, κ/α sin calcular, gold sin
congelar) — por eso NINGÚN split lleva todavía distribución real de clase deóntica ni de categoría temática: esas
dos columnas quedan `None` ("PENDIENTE_ANOTACION") en todos los splits hasta que Fase 5 cierre
(`docs/PENDIENTES_TESIS.md`). Lo único que se reporta es el conteo heurístico (`heur_modal`), señalado
explícitamente como heurística y NUNCA como clasificación real — mismo criterio que
`src/sampling/muestreo_test.py::exportar_lotes` ("El muestreo no genera etiquetas").

Fuente: `data/interim/fragmentos.parquet`, columna `split` — ya calculada por `src/run_fase1.py` con T1/T2 de
`config.yaml` (Fase 4). Este módulo NO recalcula el split, solo lo resume y exporta.

Categorías (sección 3.6 y Fase 6 del plan maestro) y su valor real en `split`:
  TRAIN            -> "train"          VALIDATION -> "val"            TEST       -> "test"
  AUX_TRAIN        -> "aux_train"       GOLD_OOD   -> "gold_ood"       NO_TEMPORAL -> "sin_fecha"
  GOLD_COMPETENCIA -> "gold_competencia" (no existe todavía como valor real: dominio `competencia` aún no tiene
                       gold propio, ítem 11 de `docs/PENDIENTES_TESIS.md` — se reporta en 0, no se inventa).

**Splits protegidos** (TEST, GOLD_OOD, GOLD_COMPETENCIA): son "el test" en el sentido de `src/guard.py` — cualquier
lectura pasa por `autorizar_test(..., "fase6_dataset")` y solo se reportan conteos/distribuciones. Su texto NO se
exporta a JSONL/CSV aquí: crear otra copia del contenido del test fuera del control de `eval_final` debilitaría la
salvaguarda que ya existe. El export de contenido real de esos splits es responsabilidad del script de evaluación
final (`proposito="eval_final"`), no de este módulo.

Salida (bajo `data/dataset/<version>/`):
  MANIFEST.json                          — versión, fecha, hash, criterios (T1/T2, versión de taxonomía),
                                            conteos por split, cuáles se exportaron y cuáles no.
  {train,validation,aux_train,no_temporal}.jsonl / .csv   — solo los splits NO protegidos, un registro por
                                                             fragmento (incluye fragmentos `confidencial=true`:
                                                             el plan permite usarlos en entrenamiento, solo
                                                             prohíbe citarlos en reportes/ejemplos/la app).
reports/dataset_<version>.md             — resumen legible de los 7 splits (solo conteos, nunca texto de
                                            fragmentos, ni de los protegidos ni de los confidenciales).

Uso:  python -m src.dataset.materializar_dataset --version dataset_v1
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd

from ..config import cargar
from ..guard import autorizar_test, exigir_revision_visual
from ..annotation.registro_anotaciones import AnotacionInvalida, validar_con_texto

VERSION_TAXONOMIA = "GROUND_TRUTH_GUIDE.md v1 (2026-09-22)"

MAPA_SPLITS = {
    "TRAIN": "train",
    "VALIDATION": "val",
    "TEST": "test",
    "AUX_TRAIN": "aux_train",
    "GOLD_OOD": "gold_ood",
    "GOLD_COMPETENCIA": "gold_competencia",
    "NO_TEMPORAL": "sin_fecha",
}
SPLITS_PROTEGIDOS = {"TEST", "GOLD_OOD", "GOLD_COMPETENCIA"}
COLUMNAS_EXPORT = ["frag_id", "doc_id", "dominio", "emisor", "jerarquia", "fecha", "texto_origen",
                   "confidencial", "heur_modal", "clase_deontica", "categoria_tematica", "split", "spans",
                   "es_obligacion", "subtipo_no_obligacion", "pares",
                   "sujeto_implicito", "annotator_id", "fecha_anotacion", "estado_anotacion", "fuente_etiqueta", "version_anotacion", "revision_visual_ok"]


def cargar_fragmentos(raiz: Path) -> pd.DataFrame:
    # Contiene candidatos de test: registrar autorización ANTES de leer, no después de filtrar.
    autorizar_test("fragmentos.parquet (resumen de splits y exportación no protegida)", "fase6_dataset")
    return pd.read_parquet(_interim(raiz) / "fragmentos.parquet")


def cargar_anotaciones(ruta: Path) -> list[dict]:
    """Solo etiquetas de desarrollo. Los gold protegidos no se abren para materializar train/val."""
    ruta = Path(ruta).resolve()
    if "gold" in {p.lower() for p in ruta.parts} or ruta.name.lower().startswith("test_"):
        autorizar_test(str(ruta), "fase6_dataset", gold=True)  # falla, propósito no permitido
    return [json.loads(l) for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()]


def integrar_anotaciones(df: pd.DataFrame, anotaciones: list[dict]) -> pd.DataFrame:
    """Une una etiqueta humana VALIDADA por fragmento de desarrollo, sin alterar texto ni split.

    La elección entre anotadores/conflictos se realiza antes, por humanos; no se escoge la primera fila.
    No acepta sugerencias IA ni etiquetas del test/piloto. Fragmentos sin etiqueta siguen en null.
    """
    if df.frag_id.isna().any() or df.frag_id.duplicated().any():
        raise AnotacionInvalida("fragmentos contiene identificadores nulos o duplicados")
    if df.groupby("doc_id").split.nunique().gt(1).any():
        raise AnotacionInvalida("un documento no puede pertenecer a dos splits")
    out = df.copy()
    # `tipo_deontico` ya no es obligatorio: un registro del esquema APROBADO trae es_obligacion / subtipo_no_obligacion / pares y deja
    # `clase_deontica` en null (el mapeo (tipo, destinatario) -> 6 clases no es parte de este paso).
    campos = {"clase_deontica": "tipo_deontico", "categoria_tematica": "categoria_tematica", "spans": "spans",
              "es_obligacion": "es_obligacion", "subtipo_no_obligacion": "subtipo_no_obligacion", "pares": "pares",
              "sujeto_implicito": "sujeto_implicito", "annotator_id": "annotator_id", "fecha_anotacion": "fecha_anotacion",
              "estado_anotacion": "estado", "fuente_etiqueta": "fuente_etiqueta", "version_anotacion": "version"}
    for campo in campos:
        out[campo] = pd.Series([None] * len(out), index=out.index, dtype=object)
    filas = out.set_index("frag_id", drop=False)
    vistos = set()
    for r in anotaciones:
        fid = r.get("frag_id")
        if not isinstance(fid, str) or fid in vistos or fid not in filas.index:
            raise AnotacionInvalida("anotación duplicada o sin fragmento original")
        vistos.add(fid)
        f = filas.loc[fid]
        if f["split"] not in {"train", "val", "aux_train"}:
            raise AnotacionInvalida("solo se incorporan anotaciones TRAIN/VAL/AUX_TRAIN; test/piloto excluidos")
        if r.get("estado") != "VALIDADO" or r.get("fuente_etiqueta") not in {"HUMANA", "ADJUDICADA"}:
            raise AnotacionInvalida("se requieren anotaciones humanas validadas, no SUGERENCIA_IA ni conflictos")
        if "texto" in r and r["texto"] != f["texto"]:
            raise AnotacionInvalida("el texto anotado no coincide con el original")
        validar_con_texto(r, f["texto"])
        if "texto_origen" in f:
            exigir_revision_visual(pd.DataFrame([f.to_dict()]))
        for campo, origen in campos.items():
            filas.at[fid, campo] = r.get(origen, [] if campo == "spans" else None)
    return filas.reset_index(drop=True)


def _top_conteo(serie: pd.Series, n: int = 15) -> dict:
    return {str(k): int(v) for k, v in serie.value_counts(dropna=False).head(n).items()}


def resumen_split(df: pd.DataFrame, nombre: str, protegido: bool) -> dict:
    n_docs = int(df["doc_id"].nunique()) if len(df) else 0
    anios = df["fecha"].dropna().dt.year if "fecha" in df and len(df) else pd.Series(dtype="int64")
    return {
        "nombre": nombre,
        "protegido": protegido,
        "n_documentos": n_docs,
        "n_fragmentos": int(len(df)),
        "por_dominio": _top_conteo(df["dominio"]) if len(df) else {},
        "por_emisor": _top_conteo(df["emisor"]) if len(df) else {},
        "por_anio": _top_conteo(anios) if len(anios) else {},
        "heur_modal_conteo": _top_conteo(df["heur_modal"]) if len(df) else {},
        "por_jerarquia": _top_conteo(df["jerarquia"]) if len(df) and "jerarquia" in df else {},
        "n_anotados": int((df.clase_deontica.notna() | (df.es_obligacion.notna() if "es_obligacion" in df else False)).sum()) if "clase_deontica" in df else 0,
        "es_obligacion_real": _top_conteo(df.es_obligacion.dropna()) if "es_obligacion" in df and df.es_obligacion.notna().any() else None,
        "clase_deontica_real": _top_conteo(df.clase_deontica.dropna()) if "clase_deontica" in df and df.clase_deontica.notna().any() else None,
        "categoria_tematica_real": _top_conteo(df.categoria_tematica.dropna()) if "categoria_tematica" in df and df.categoria_tematica.notna().any() else None,
        "nota_etiquetas": "Solo etiquetas humanas validadas; null significa pendiente. heur_modal es estratificación, nunca gold.",
    }


def exportar_split(df: pd.DataFrame, destino: Path, nombre_archivo: str) -> str | None:
    if not len(df):
        return None
    out = df.copy()
    fecha_valida = out["fecha"].notna().tolist()
    out["fecha"] = out["fecha"].dt.strftime("%Y-%m-%d")
    for c in ("clase_deontica", "categoria_tematica", "spans", "es_obligacion", "subtipo_no_obligacion", "pares"):
        if c not in out:
            out[c] = None
    out = out[[c for c in COLUMNAS_EXPORT if c in out.columns] + ["texto"]]
    # pandas convierte silenciosamente un `None` asignado por .loc en una columna de fechas ya
    # convertida a texto en NaN (float) en vez de dejarlo en None -- se corrige aqui, sobre los
    # dicts ya materializados, donde asignar None es siempre None.
    registros = out.to_dict(orient="records")
    for r, valida in zip(registros, fecha_valida):
        if not valida:
            r["fecha"] = None
        for k, v in r.items():
            if not isinstance(v, (list, dict)) and pd.isna(v):
                r[k] = None
    jsonl_path = destino / f"{nombre_archivo}.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for r in registros:
            fh.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    for c in ("spans", "pares"):
        if c in out:
            out[c] = [json.dumps(r[c], ensure_ascii=False, allow_nan=False) for r in registros]
    out.to_csv(destino / f"{nombre_archivo}.csv", index=False, encoding="utf-8-sig")
    return hashlib.sha256(jsonl_path.read_bytes()).hexdigest()


def escribir_informe(ruta: Path, resumenes: dict[str, dict], excluidos: dict) -> None:
    L: list[str] = []
    A = L.append
    A("# Dataset experimental — resumen de splits (Fase 6, andamiaje)\n")
    A("Se reporta la cobertura real de etiquetas humanas validadas. Los conteos de `heur_modal` son heurística, no gold.\n")
    A("| Split | Protegido | Documentos | Fragmentos | Anotados | Dominios (top) |")
    A("|---|---|---|---|---|---|")
    for nombre, r in resumenes.items():
        dominios = ", ".join(f"{k}:{v}" for k, v in r["por_dominio"].items())
        A(f"| {nombre} | {'sí' if r['protegido'] else 'no'} | {r['n_documentos']} | {r['n_fragmentos']} | {r['n_anotados']} | {dominios} |")
    A(f"\n_Informativo, fuera de las 7 categorías del plan: `excluido` ({excluidos['n_fragmentos']} fragmentos, "
      f"{excluidos['n_documentos']} documentos) -- no procesados por exclusiones de la sección 3.2 del plan maestro._\n")
    ruta.write_text("\n".join(L) + "\n", encoding="utf-8")


def _interim(raiz: Path) -> Path:
    """data/interim, o data/interim_<v> si NLP_SALIDA_VERSION=<v> (corpus v2); ver run_fase1._rutas."""
    v = os.environ.get("NLP_SALIDA_VERSION", "").strip()
    return raiz / "data" / (f"interim_{v}" if v else "interim")


def _reportes(raiz: Path) -> Path:
    v = os.environ.get("NLP_SALIDA_VERSION", "").strip()
    return raiz / (f"reports_{v}" if v else "reports")


def main() -> None:
    ap = argparse.ArgumentParser(description="Materializa y resume los splits del dataset experimental (Fase 6, andamiaje)")
    ap.add_argument("--version", default="dataset_v1")
    ap.add_argument("--forzar", action="store_true", help="sobrescribe una version existente (por defecto se rehusa)")
    ap.add_argument("--anotaciones", type=Path, help="JSONL de anotaciones humanas VALIDADO, solo train/val/aux_train")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.version):
        raise SystemExit("version debe ser un nombre simple, sin rutas")

    cfg = cargar()
    raiz: Path = cfg["_raiz"]
    destino = raiz / "data" / "dataset" / args.version
    if destino.exists() and not args.forzar:
        raise SystemExit(f"{destino} ya existe -- usa --version otro_nombre o --forzar")
    df = cargar_fragmentos(raiz)
    df = integrar_anotaciones(df, cargar_anotaciones(args.anotaciones) if args.anotaciones else [])
    destino.mkdir(parents=True, exist_ok=True)
    resumenes: dict[str, dict] = {}
    hashes: dict[str, str] = {}
    exportados: dict[str, bool] = {}

    for nombre, valor_split in MAPA_SPLITS.items():
        protegido = nombre in SPLITS_PROTEGIDOS
        sub = df[df["split"] == valor_split]
        if protegido:
            autorizar_test(f"fragmentos.parquet[split={valor_split}]", "fase6_dataset")
        resumenes[nombre] = resumen_split(sub, nombre, protegido)
        if protegido:
            exportados[nombre] = False
        else:
            h = exportar_split(sub, destino, nombre.lower())
            exportados[nombre] = h is not None
            if h:
                hashes[nombre.lower()] = h

    excluidos_df = df[df["split"] == "excluido"]
    excluidos = {"n_fragmentos": int(len(excluidos_df)), "n_documentos": int(excluidos_df["doc_id"].nunique())}

    manifest = {
        "version": args.version,
        "fecha": dt.datetime.now().isoformat(timespec="seconds"),
        "estado": "borrador",
        "anotaciones_hash": hashlib.sha256(args.anotaciones.read_bytes()).hexdigest() if args.anotaciones else None,
        "criterios": {
            "T1": str(cfg["splits"]["T1"]),
            "T2": str(cfg["splits"]["T2"]),
            "splits_aprobados": bool(cfg["splits"]["aprobados"]),
            "version_taxonomia": VERSION_TAXONOMIA,
            "config_hash": cfg["_hash"],
        },
        "splits": {nombre: {**{k: v for k, v in r.items() if k != "nombre"}, "exportado": exportados[nombre]}
                   for nombre, r in resumenes.items()},
        "excluido_informativo": excluidos,
        "hashes_export": hashes,
        "nota": "Dataset versionado con cobertura real de anotaciones. No implica gold congelado ni experimento terminado.",
    }
    (destino / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    reportes = _reportes(raiz)
    reportes.mkdir(parents=True, exist_ok=True)
    escribir_informe(reportes / f"dataset_{args.version}.md", resumenes, excluidos)

    print(f"Manifest: {destino / 'MANIFEST.json'}")
    print(f"Informe:  {reportes / f'dataset_{args.version}.md'}")
    for nombre, r in resumenes.items():
        estado = "protegido, solo conteo" if r["protegido"] else ("exportado" if exportados[nombre] else "vacio")
        print(f"  {nombre}: {r['n_documentos']} docs, {r['n_fragmentos']} fragmentos ({estado})")


if __name__ == "__main__":
    main()
