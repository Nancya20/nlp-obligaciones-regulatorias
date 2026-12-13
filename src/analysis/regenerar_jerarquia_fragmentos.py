"""Propaga la jerarquía corregida del inventario a `data/interim/fragmentos.parquet` (columnas `jerarquia` y, si depende de ella, `forma_acto`).

Parte del inventario ya regenerado con `regenerar_jerarquia_inventario` (columnas `jerarquia_original` y `jerarquia_corregida`). Para cada
fragmento toma la `jerarquia` de su documento; `forma_acto` se recalcula con `src.corpus.acto.forma_acto` solo en los documentos cuya
jerarquía cambió Y cuya forma de acto la determina esa función (los documentos descargados del sitio de ARCOTEL ya tienen su `forma_acto` fijada por
origen en `run_fase1` y no se tocan). Un cambio de `forma_acto` solo se acepta si `es_acto_normativo` no cambia: si cambiara, arrastraría
`acto_normativo`, el split y los pools, y se aborta. El inventario recibe el mismo `forma_acto` corregido.

  --control   no escribe: comprueba que la `jerarquia` actual de los fragmentos coincide con `jerarquia_original` del inventario (parte
              de un estado consistente) y cuenta lo que cambiaría.
  --aplicar   escribe fragmentos.parquet e inventario (copias previas `*.pre_fix_jerarquia_frag`), exige que las demás columnas queden
              idénticas y registra las huellas en `data/interim/MANIFEST_fase1.json` (lista `regeneraciones`).

No lee texto. No toca `pool_gold_telecom.parquet`, `candidatos_test_periodo.parquet` ni las muestras (su huella está fijada).

Uso: python -m src.analysis.regenerar_jerarquia_fragmentos --control | --aplicar
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..corpus.acto import es_acto_normativo, forma_acto

RAIZ = Path(__file__).resolve().parents[2]
INTERIM = RAIZ / "data" / "interim"


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def forma_acto_corregida(inv: pd.DataFrame) -> pd.Series:
    """`forma_acto` por documento tras la corrección; solo difiere del actual donde cambió la jerarquía y la determina `forma_acto()`."""
    cambio = inv["jerarquia_original"].fillna("") != inv["jerarquia_corregida"].fillna("")
    nueva = inv["forma_acto"].copy()
    for doc_id in inv.index[cambio]:
        r = inv.loc[doc_id]
        candidata = forma_acto(r["jerarquia_corregida"], bool(r["menciona_norma_tecnica"]))
        if r["origen"] == "documentacion_local" and candidata != r["forma_acto"]:
            antes = es_acto_normativo(r["forma_acto"], r["tipo_documento"], r["alcance_acto"])
            despues = es_acto_normativo(candidata, r["tipo_documento"], r["alcance_acto"])
            if antes != despues:
                raise SystemExit(f"{doc_id}: cambiar forma_acto cambiaría acto_normativo ({antes} -> {despues}); se aborta")
            nueva.loc[doc_id] = candidata
    return nueva


def _reemplazar(tabla: pa.Table, nombre: str, valores: list) -> pa.Table:
    i = tabla.schema.get_field_index(nombre)
    return tabla.set_column(i, tabla.schema.field(i), pa.array(valores, type=tabla.schema.field(i).type))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--control", action="store_true")
    g.add_argument("--aplicar", action="store_true")
    ap.add_argument("--interim", type=Path, default=INTERIM)
    a = ap.parse_args()
    inv_pq, inv_csv, frag_pq = (a.interim / n for n in ("inventario_docs.parquet", "inventario_docs.csv", "fragmentos.parquet"))
    inv = pd.read_parquet(inv_pq).set_index("doc_id", drop=False)
    inv = inv[inv["doc_id"].notna()]
    jer_nueva = inv["jerarquia_corregida"].to_dict()
    jer_original = inv["jerarquia_original"].to_dict()
    forma_nueva = forma_acto_corregida(inv).to_dict()
    tabla = pq.read_table(frag_pq)
    docs = tabla.column("doc_id").to_pylist()
    jer_actual = tabla.column("jerarquia").to_pylist()
    forma_actual = tabla.column("forma_acto").to_pylist()
    incoherentes = sum(1 for d, j in zip(docs, jer_actual) if (jer_original.get(d) or None) != (j or None))
    print(f"fragmentos: {len(docs)} | con jerarquia distinta de jerarquia_original del inventario (debe ser 0): {incoherentes}")
    nuevos_j = [jer_nueva.get(d, j) for d, j in zip(docs, jer_actual)]
    nuevos_f = [forma_nueva.get(d, f) for d, f in zip(docs, forma_actual)]
    cj = [i for i, (x, y) in enumerate(zip(jer_actual, nuevos_j)) if x != y]
    cf = [i for i, (x, y) in enumerate(zip(forma_actual, nuevos_f)) if x != y]
    splits = tabla.column("split").to_pylist()
    print(f"cambian de jerarquia: {len(cj)} fragmentos en {len({docs[i] for i in cj})} documentos | por split:",
          {s: sum(1 for i in cj if splits[i] == s) for s in sorted({str(splits[i]) for i in cj})})
    print(f"cambian de forma_acto: {len(cf)} fragmentos en {len({docs[i] for i in cf})} documentos")
    if a.control:
        raise SystemExit(0 if incoherentes == 0 else 1)
    if incoherentes:
        raise SystemExit("estado inconsistente: no se escribe nada")
    previas = [(r, r.with_name(r.name + ".pre_fix_jerarquia_frag")) for r in (frag_pq, inv_pq, inv_csv)]
    if any(p.exists() for _, p in previas):
        raise SystemExit("ya existe una copia previa: no se sobrescribe")
    antes = {r.name: sha256(r) for r, _ in previas}
    nueva = _reemplazar(_reemplazar(tabla, "jerarquia", nuevos_j), "forma_acto", nuevos_f)
    assert nueva.drop(["jerarquia", "forma_acto"]).equals(tabla.drop(["jerarquia", "forma_acto"])), "las demás columnas deben quedar idénticas"
    inv_total = pd.read_parquet(inv_pq)
    inv_nuevo = inv_total.copy()
    for d, f in forma_nueva.items():
        inv_nuevo.loc[inv_nuevo["doc_id"] == d, "forma_acto"] = f
    resto = [c for c in inv_total.columns if c != "forma_acto"]
    assert inv_nuevo[resto].equals(inv_total[resto])
    tmp = a.interim / "_control_inventario.csv"
    inv_total.to_csv(tmp, index=False, encoding="utf-8-sig")
    if tmp.read_bytes() != inv_csv.read_bytes():
        tmp.unlink()
        raise SystemExit("el CSV del inventario no se reproduce byte a byte: no se escribe nada")
    tmp.unlink()
    for r, p in previas:
        shutil.copy2(r, p)
    pq.write_table(nueva, frag_pq, compression="snappy")
    inv_nuevo.to_csv(inv_csv, index=False, encoding="utf-8-sig")
    inv_nuevo.to_parquet(inv_pq)
    leido = pq.read_table(frag_pq)
    assert leido.drop(["jerarquia", "forma_acto"]).equals(tabla.drop(["jerarquia", "forma_acto"]))
    assert leido.column("jerarquia").to_pylist() == nuevos_j and leido.column("forma_acto").to_pylist() == nuevos_f
    despues = {r.name: sha256(r) for r, _ in previas}
    manifiesto = a.interim / "MANIFEST_fase1.json"
    if manifiesto.exists():
        m = json.loads(manifiesto.read_text(encoding="utf-8"))
        m.setdefault("regeneraciones", []).append({
            "fecha": dt.datetime.now().isoformat(timespec="seconds"), "archivo": "fragmentos.parquet e inventario_docs.{csv,parquet}",
            "columnas": ["jerarquia", "forma_acto"], "motivo": "jerarquía corregida propagada a los fragmentos (fix/jerarquia-inventario)",
            "sha256_anterior": antes, "sha256_nuevo": despues,
            "fragmentos_que_cambian_jerarquia": len(cj), "fragmentos_que_cambian_forma_acto": len(cf)})
        m["salidas"]["fragmentos.parquet"] = despues["fragmentos.parquet"]
        m["salidas"]["inventario_docs.csv"] = despues["inventario_docs.csv"]
        manifiesto.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    for k in antes:
        print(f"{k}\n  anterior {antes[k]}\n  nuevo    {despues[k]}")


if __name__ == "__main__":
    main()
